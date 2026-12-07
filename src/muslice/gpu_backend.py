# -*- coding: utf-8 -*-
"""Default-on discrete GPU acceleration for MuSlice (float64 CuPy & OpenCL).

Accelerates dense 2D ``(energy_keV, thickness_mm)`` SXRD/SAXS Beer-Lambert
transmission surfaces, multi-layer window/air stack optical-depth budgets,
diffracted-intensity figure-of-merit maps (``t_eff * exp(-mu_eff * t - mut_other)``),
and optimal sample thickness curves on discrete NVIDIA RTX GPUs while avoiding
unified-memory integrated GPUs (e.g. AMD Radeon gfx1036).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import os
import threading
from typing import Any
import warnings

import numpy as np

try:
    import xraydb
except Exception:
    xraydb = None

CM_PER_MM = 0.1

_DEVICE_OVERRIDE: ContextVar[str | None] = ContextVar("muslice_device_override", default=None)

_CPU_TOKENS = frozenset({"0", "false", "no", "off", "cpu", "none", "disable", "disabled"})
_AUTO_TOKENS = frozenset({"1", "true", "yes", "on", "auto", "gpu"})
_CUPY_TOKENS = frozenset({"cuda", "cupy"})
_OPENCL_TOKENS = frozenset({"opencl", "cl"})
_OPENCL_CACHE_MAX = 8
_OPENCL_CACHE_LOCK = threading.RLock()
_CUPY_LOCK = threading.RLock()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    cls_name = type(exc).__name__.lower()
    mod_name = type(exc).__module__.lower()
    msg = str(exc).lower()
    if "outofmemory" in cls_name or "out_of_memory" in cls_name:
        return True
    if "cupy" in mod_name and (
        "out of memory" in msg or "memoryallocation" in cls_name or "cudaerroroutofmemory" in msg
    ):
        return True
    if "pyopencl" in mod_name and (
        "mem_object_allocation_failure" in msg
        or "out_of_resources" in msg
        or "out_of_host_memory" in msg
    ):
        return True
    return False


def _free_cupy_pool(cp_mod: Any) -> None:
    get_pool = getattr(cp_mod, "get_default_memory_pool", None)
    if callable(get_pool):
        try:
            get_pool().free_all_blocks()
        except Exception:
            pass


@dataclass(frozen=True)
class GPUBackendInfo:
    backend: str  # "cupy", "opencl", or "cpu"
    device_name: str
    platform_name: str = ""
    platform_index: int | None = None
    device_index: int | None = None
    vendor_id: int = 0
    compute_units: int = 0
    vram_total_bytes: int = 0
    vram_free_bytes: int = 0
    host_unified_memory: bool = False
    supports_fp64: bool = True


@contextmanager
def device_context(device: str | None):
    """Temporarily override compute device selection (`auto`, `cpu`, `cupy`, `opencl`)."""
    if device is not None:
        resolve_device_preference(device)
    token = _DEVICE_OVERRIDE.set(device)
    try:
        yield
    finally:
        _DEVICE_OVERRIDE.reset(token)


def resolve_device_preference(device: str | None = None) -> str:
    raw = device
    if raw is None:
        raw = _DEVICE_OVERRIDE.get()
    if raw is None:
        for env_name in ("MUSLICE_DEVICE", "SYNRAD_GPU"):
            val = os.environ.get(env_name)
            if val is not None and val.strip():
                raw = val
                break
    if raw is None:
        return "auto"
    token = str(raw).strip().lower()
    if token in _CPU_TOKENS:
        return "cpu"
    if token in _AUTO_TOKENS:
        return "auto"
    if token in _CUPY_TOKENS:
        return "cupy"
    if token in _OPENCL_TOKENS:
        return "opencl"
    raise ValueError(
        f"Unsupported device preference {raw!r}; expected one of 'auto', 'cpu', 'cupy', or 'opencl'."
    )


def score_opencl_device(platform: Any, device: Any) -> tuple[int, int, int, int, int]:
    """Rank discrete NVIDIA GPUs first; never prefer unified-memory iGPUs (gfx1036)."""
    plat_name = str(getattr(platform, "name", "") or "").upper()
    dev_name = str(getattr(device, "name", "") or "").upper()
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified = bool(getattr(device, "host_unified_memory", False))
    cu = int(getattr(device, "max_compute_units", 0) or 0)
    mem = int(getattr(device, "global_mem_size", 0) or 0)

    is_nvidia = (
        vendor_id == 0x10DE
        or "NVIDIA" in plat_name
        or "NVIDIA" in dev_name
        or "RTX" in dev_name
        or "GEFORCE" in dev_name
        or "TESLA" in dev_name
        or "QUADRO" in dev_name
    )
    is_igpu = (
        "GFX1036" in dev_name
        or "RADEON(TM) GRAPHICS" in dev_name
        or "UHD GRAPHICS" in dev_name
        or "IRIS" in dev_name
    )
    is_discrete = (not unified) and (not is_igpu) and (cu > 2 or is_nvidia)
    return (
        1 if (is_nvidia and is_discrete) else 0,
        1 if is_discrete else 0,
        1 if is_nvidia else 0,
        cu,
        mem if is_discrete else min(mem, 4 * 1024**3),
    )


def _device_supports_fp64(device: Any) -> bool:
    if int(getattr(device, "double_fp_config", 0) or 0) != 0:
        return True
    exts = str(getattr(device, "extensions", "") or "")
    return "cl_khr_fp64" in exts or "cl_amd_fp64" in exts


def select_opencl_device(
    *,
    require_fp64: bool = True,
    platforms: list[Any] | None = None,
    strict: bool = False,
) -> tuple[int, int, GPUBackendInfo] | None:
    if platforms is None:
        try:
            import pyopencl as cl

            platforms = list(cl.get_platforms())
            gpu_type = cl.device_type.GPU
        except Exception as exc:
            if strict:
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    f"OpenCL backend requested explicitly, but initialization failed: {exc}"
                ) from exc
            if not isinstance(exc, ImportError):
                warnings.warn(f"OpenCL probe failed ({exc}); falling back.", RuntimeWarning, stacklevel=2)
            return None
    else:
        gpu_type = None

    candidates: list[tuple[tuple[int, int, int, int, int], int, int, GPUBackendInfo]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = plat.get_devices(device_type=gpu_type) if gpu_type is not None else plat.get_devices()
        except Exception:
            continue
        for d_idx, dev in enumerate(devs):
            fp64 = _device_supports_fp64(dev)
            if require_fp64 and not fp64:
                continue
            rank = score_opencl_device(plat, dev)
            mem = int(getattr(dev, "global_mem_size", 0) or 0)
            info = GPUBackendInfo(
                backend="opencl",
                device_name=str(getattr(dev, "name", "OpenCL GPU")).strip(),
                platform_name=str(getattr(plat, "name", "")).strip(),
                platform_index=p_idx,
                device_index=d_idx,
                vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
                compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
                vram_total_bytes=mem,
                vram_free_bytes=int(mem * 0.8),
                host_unified_memory=bool(getattr(dev, "host_unified_memory", False)),
                supports_fp64=fp64,
            )
            candidates.append((rank, -p_idx, -d_idx, info))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    assert best.platform_index is not None and best.device_index is not None
    return best.platform_index, best.device_index, best


def _probe_cupy(*, strict: bool = False) -> GPUBackendInfo | None:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
            if strict:
                raise RuntimeError("CuPy backend requested explicitly, but no CUDA device was found.")
            return None
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        raw_name = props.get("name", b"CUDA GPU")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return GPUBackendInfo(
            backend="cupy",
            device_name=name,
            platform_name="NVIDIA CUDA",
            platform_index=0,
            device_index=dev_id,
            vendor_id=0x10DE,
            compute_units=int(props.get("multiProcessorCount", 0) or 0),
            vram_total_bytes=int(total_b),
            vram_free_bytes=int(free_b),
            host_unified_memory=bool(props.get("integrated", 0)),
            supports_fp64=True,
        )
    except Exception as exc:
        if strict:
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"CuPy backend requested explicitly, but initialization failed: {exc}") from exc
        if not isinstance(exc, ImportError):
            warnings.warn(f"CuPy probe failed ({exc}); falling back.", RuntimeWarning, stacklevel=2)
        return None


def get_gpu_backend(device: str | None = None, *, require_fp64: bool = True) -> GPUBackendInfo:
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    if pref == "cupy":
        cu = _probe_cupy(strict=True)
        assert cu is not None
        return cu
    if pref == "opencl":
        cl_sel = select_opencl_device(require_fp64=require_fp64, strict=True)
        if cl_sel is None:
            raise RuntimeError(
                "OpenCL FP64 backend requested explicitly, but no suitable OpenCL GPU device was found."
            )
        return cl_sel[2]
    cu = _probe_cupy(strict=False)
    if cu is not None:
        return cu
    cl_sel = select_opencl_device(require_fp64=require_fp64, strict=False)
    if cl_sel is not None:
        return cl_sel[2]
    return GPUBackendInfo(backend="cpu", device_name="CPU fallback")


def estimate_vram_batch_size(
    bytes_per_row: int,
    *,
    device: str | None = None,
    vram_fraction: float = 0.65,
    min_batch: int = 16,
    max_batch: int = 65536,
) -> int:
    item_b = max(64, int(bytes_per_row))
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu" or info.vram_free_bytes <= 0:
        budget = 512 * 1024 * 1024
    else:
        budget = int(min(info.vram_free_bytes, 16 * 1024**3) * float(vram_fraction))
    return max(int(min_batch), min(int(max_batch), budget // item_b))


# ---------------------------------------------------------------------------
# OpenCL C float64 kernel for dense 2D (energy, thickness) Beer-Lambert maps
# ---------------------------------------------------------------------------

_OPENCL_CACHE: dict[tuple[int, int], tuple[Any, Any, Any, threading.RLock]] = {}

_OPENCL_MUSLICE_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void beer_lambert_map_2d_f64(
    __global const double* mu_eff_per_mm,  // (N_E,)
    __global const double* exp_neg_mo,     // (N_E,)
    __global const double* thicknesses_mm, // (N_t,)
    const double tilt_factor,
    const int n_e,
    const int n_t,
    __global double* out_t_sample,         // (N_E, N_t)
    __global double* out_t_total,          // (N_E, N_t)
    __global double* out_fom               // (N_E, N_t)
) {
    const int gid = get_global_id(0);
    if (gid >= n_e * n_t) return;
    const int e_i = gid / n_t;
    const int t_i = gid - e_i * n_t;

    const double mu_e = mu_eff_per_mm[e_i];
    const double emo_e = exp_neg_mo[e_i];
    const double t_mm = thicknesses_mm[t_i];

    const double tr_s = exp(-mu_e * t_mm);
    const double tr_tot = tr_s * emo_e;
    out_t_sample[gid] = tr_s;
    out_t_total[gid] = tr_tot;
    out_fom[gid] = (t_mm * tilt_factor) * tr_tot;
}
"""


_CUPY_MAP_KERNEL: Any = None


def _get_cupy_map_kernel() -> Any:
    global _CUPY_MAP_KERNEL
    with _CUPY_LOCK:
        if _CUPY_MAP_KERNEL is not None:
            return _CUPY_MAP_KERNEL
        import cupy as cp

        _CUPY_MAP_KERNEL = cp.ElementwiseKernel(
            "float64 mu_e, float64 emo_e, float64 t_mm, float64 tilt_factor",
            "float64 tr_s, float64 tr_tot, float64 fom",
            """
            const double s = exp(-mu_e * t_mm);
            const double tot = s * emo_e;
            tr_s = s;
            tr_tot = tot;
            fom = (t_mm * tilt_factor) * tot;
            """,
            "muslice_beer_lambert_2d_f64",
        )
        return _CUPY_MAP_KERNEL


def _get_opencl_muslice_kernel(plat_idx: int, dev_idx: int) -> tuple[Any, Any, Any, threading.RLock]:
    key = (plat_idx, dev_idx)
    with _OPENCL_CACHE_LOCK:
        cached = _OPENCL_CACHE.get(key)
        if cached is not None:
            return cached
        import pyopencl as cl

        plat = cl.get_platforms()[plat_idx]
        dev = plat.get_devices(device_type=cl.device_type.GPU)[dev_idx]
        ctx = cl.Context([dev])
        queue = cl.CommandQueue(ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prg = cl.Program(ctx, _OPENCL_MUSLICE_SRC).build()
            kern = cl.Kernel(prg, "beer_lambert_map_2d_f64")
        if len(_OPENCL_CACHE) >= _OPENCL_CACHE_MAX:
            _OPENCL_CACHE.pop(next(iter(_OPENCL_CACHE)))
        entry = (ctx, queue, kern, threading.RLock())
        _OPENCL_CACHE[key] = entry
        return entry


def _normalize_w_mass(w_mass: Mapping[str, float], label: str = "w_mass") -> tuple[list[str], np.ndarray]:
    if not w_mass:
        raise ValueError(f"{label} must be a non-empty mapping.")
    syms = list(w_mass.keys())
    raw = np.array([float(w_mass[s]) for s in syms], dtype=np.float64)
    if np.any(~np.isfinite(raw)) or np.any(raw < 0.0):
        raise ValueError(f"{label} values must be finite and non-negative.")
    total_w = float(np.sum(raw))
    if not math.isfinite(total_w) or total_w <= 0.0:
        raise ValueError(f"{label} sum must be positive.")
    return syms, raw / total_w


def _validate_target_and_tilt(target_transmission: float, incident_angle_deg: float) -> tuple[float, float]:
    t_val = float(target_transmission)
    if not math.isfinite(t_val) or not (0.0 < t_val < 1.0):
        raise ValueError("target_transmission must be strictly between 0 and 1.")
    ang_val = float(incident_angle_deg)
    if not math.isfinite(ang_val):
        raise ValueError("incident_angle_deg must be finite.")
    cos_tilt = math.cos(math.radians(ang_val))
    if cos_tilt <= 1e-12:
        raise ValueError("incident_angle_deg too large (cos <= 0).")
    return t_val, 1.0 / cos_tilt


def mu_over_rho_elements_grid_cm2_g(
    symbols: Sequence[str],
    energies_keV: np.ndarray,
    *,
    kind: str = "total",
    source: str = "elam",
) -> np.ndarray:
    """Tabulate elemental mass attenuation ``(len(symbols), N_E)`` in cm^2/g."""
    if xraydb is None:
        raise RuntimeError("Attenuation lookup requires xraydb (pip install xraydb).")
    e_arr = np.asarray(energies_keV, dtype=np.float64)
    if e_arr.ndim != 1 or e_arr.size == 0 or np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
        raise ValueError("energies_keV must be a 1D positive finite array.")
    e_eV = e_arr * 1000.0
    use_chantler = source.strip().lower() == "chantler"

    table = np.empty((len(symbols), e_eV.size), dtype=np.float64)
    for idx, sym in enumerate(symbols):
        if use_chantler:
            vals = xraydb.mu_chantler(sym, e_eV)
        else:
            vals = xraydb.mu_elam(sym, e_eV, kind=kind)
        arr_v = np.asarray(vals, dtype=np.float64)
        if arr_v.ndim == 0:
            table[idx, :] = float(arr_v)
        else:
            table[idx, :] = arr_v
    return table


def evaluate_transmission_map_gpu(
    energies_keV: Sequence[float] | np.ndarray,
    thicknesses_mm: Sequence[float] | np.ndarray,
    *,
    w_mass: Mapping[str, float] | None = None,
    density_g_cm3: float | None = None,
    mu_per_mm_override: Sequence[float] | np.ndarray | None = None,
    incident_angle_deg: float = 0.0,
    kind: str = "total",
    source: str = "elam",
    stack_layers: Sequence[Mapping[str, Any]] | None = None,
    target_transmission: float = 0.5,
    target_scope_total: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate dense 2D ``(energy, thickness)`` Beer-Lambert transmission & optimal thickness maps.

    Computes in float64 on discrete RTX GPU (CuPy / OpenCL) with automatic CPU fallback:
    - ``transmission_sample``: ``(N_E, N_t)`` ``exp(-mu_eff(E) * t)``
    - ``transmission_total``: ``(N_E, N_t)`` ``exp(-(mu_eff(E) * t + mut_other(E)))``
    - ``scattering_fom``: ``(N_E, N_t)`` ``t_eff * exp(-(mu_eff(E) * t + mut_other(E)))``
    - ``optimal_thickness_mm``: ``(N_E,)`` sample thickness achieving ``target_transmission``
      (``NaN`` if non-sample layers already exceed the target budget when ``target_scope_total=True``)
    - ``fom_optimal_thickness_mm``: ``(N_E,)`` ``1 / mu_eff(E)`` maximizing transmission diffraction SNR
    """
    pref = resolve_device_preference(device)
    e_arr = np.ascontiguousarray(energies_keV, dtype=np.float64)
    t_arr = np.ascontiguousarray(thicknesses_mm, dtype=np.float64)
    if e_arr.ndim != 1 or e_arr.size == 0 or np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
        raise ValueError("energies_keV must be a 1D positive finite array.")
    if t_arr.ndim != 1 or t_arr.size == 0 or np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
        raise ValueError("thicknesses_mm must be a 1D non-negative finite array.")
    target_tr, tilt_factor = _validate_target_and_tilt(target_transmission, incident_angle_deg)

    n_e = e_arr.size
    n_t = t_arr.size

    if mu_per_mm_override is not None:
        mu_mm = np.ascontiguousarray(mu_per_mm_override, dtype=np.float64)
        if mu_mm.shape != (n_e,) or np.any(~np.isfinite(mu_mm)) or np.any(mu_mm <= 0.0):
            raise ValueError("mu_per_mm_override must be positive finite array matching energies_keV.")
        mu_over_rho = np.full(n_e, np.nan, dtype=np.float64)
    else:
        if not w_mass or density_g_cm3 is None:
            raise ValueError("Provide (w_mass and positive density_g_cm3) or mu_per_mm_override.")
        rho_val = float(density_g_cm3)
        if not math.isfinite(rho_val) or rho_val <= 0.0:
            raise ValueError("Provide (w_mass and positive density_g_cm3) or mu_per_mm_override.")
        syms, weights = _normalize_w_mass(w_mass, label="w_mass")
        elem_table = mu_over_rho_elements_grid_cm2_g(syms, e_arr, kind=kind, source=source)
        mu_over_rho = weights @ elem_table
        mu_mm = mu_over_rho * rho_val * CM_PER_MM

    mu_eff = np.ascontiguousarray(mu_mm * tilt_factor, dtype=np.float64)

    mut_other = np.zeros(n_e, dtype=np.float64)
    if stack_layers:
        for idx_l, layer in enumerate(stack_layers):
            raw_t = layer.get("thickness_mm", layer.get("t_mm", 0.0))
            l_t = 0.0 if raw_t is None else float(raw_t)
            if not math.isfinite(l_t) or l_t < 0.0:
                raise ValueError(f"stack layer {idx_l} thickness_mm must be finite and non-negative.")
            if l_t == 0.0:
                continue
            if "mu_per_mm" in layer and layer["mu_per_mm"] is not None:
                l_mu = np.asarray(layer["mu_per_mm"], dtype=np.float64)
                if l_mu.ndim == 0:
                    l_mu_val = float(l_mu)
                    if not math.isfinite(l_mu_val) or l_mu_val < 0.0:
                        raise ValueError(f"stack layer {idx_l} mu_per_mm must be finite and non-negative.")
                    mut_other += l_mu_val * l_t
                else:
                    if l_mu.shape != (n_e,) or np.any(~np.isfinite(l_mu)) or np.any(l_mu < 0.0):
                        raise ValueError(f"stack layer {idx_l} mu_per_mm must be finite non-negative matching energies_keV.")
                    mut_other += l_mu * l_t
            elif "w_mass" in layer and layer["w_mass"] is not None:
                raw_rho = layer.get("density_g_cm3", layer.get("rho", 0.0))
                l_rho = 0.0 if raw_rho is None else float(raw_rho)
                if not math.isfinite(l_rho) or l_rho < 0.0:
                    raise ValueError(f"stack layer {idx_l} density_g_cm3 must be finite and non-negative.")
                if l_rho == 0.0:
                    continue
                lsyms, lweights = _normalize_w_mass(layer["w_mass"], label=f"stack layer {idx_l} w_mass")
                ltab = mu_over_rho_elements_grid_cm2_g(lsyms, e_arr, kind=kind, source=source)
                mut_other += (lweights @ ltab) * l_rho * CM_PER_MM * l_t

    info = get_gpu_backend(device, require_fp64=True)
    use_gpu = info.backend != "cpu" and (n_e * n_t >= 2048 or pref in {"cupy", "opencl"})
    bytes_per_e = max(256, n_t * 8 * 4)
    e_chunk = (
        estimate_vram_batch_size(bytes_per_e, device=device, min_batch=16, max_batch=32768)
        if use_gpu
        else n_e
    )
    exp_neg_mo = np.ascontiguousarray(np.exp(-mut_other), dtype=np.float64)

    tr_sample = np.empty((n_e, n_t), dtype=np.float64)
    tr_total = np.empty((n_e, n_t), dtype=np.float64)
    fom_map = np.empty((n_e, n_t), dtype=np.float64)
    done_gpu = False

    if use_gpu and info.backend == "cupy":
        cur_chunk = max(1, min(n_e, e_chunk))
        try:
            import cupy as cp

            kern_cu = _get_cupy_map_kernel()
            g_t = cp.asarray(t_arr)[None, :]  # (1, n_t)
            pos = 0
            while pos < n_e:
                end = min(n_e, pos + cur_chunk)
                m = end - pos
                try:
                    g_mue = cp.asarray(mu_eff[pos:end])[:, None]
                    g_emo = cp.asarray(exp_neg_mo[pos:end])[:, None]
                    ts = cp.empty((m, n_t), dtype=cp.float64)
                    tt = cp.empty((m, n_t), dtype=cp.float64)
                    fm = cp.empty((m, n_t), dtype=cp.float64)
                    kern_cu(g_mue, g_emo, g_t, float(tilt_factor), ts, tt, fm)
                    tr_sample[pos:end] = cp.asnumpy(ts)
                    tr_total[pos:end] = cp.asnumpy(tt)
                    fom_map[pos:end] = cp.asnumpy(fm)
                    pos = end
                except Exception as exc:
                    if _is_oom_error(exc):
                        _free_cupy_pool(cp)
                        if cur_chunk > 1:
                            cur_chunk = max(1, cur_chunk // 2)
                            continue
                        warnings.warn(
                            f"CuPy transmission map OOM at chunk=1 ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        done_gpu = False
                        break
                    raise
            else:
                done_gpu = True
        except Exception as exc:
            if _is_oom_error(exc):
                try:
                    import cupy as cp_mod

                    _free_cupy_pool(cp_mod)
                except Exception:
                    pass
                warnings.warn(
                    f"CuPy transmission map OOM ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                done_gpu = False
            elif pref == "cupy":
                raise
            else:
                warnings.warn(
                    f"CuPy transmission map failed ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                done_gpu = False

    if (
        (not done_gpu)
        and use_gpu
        and info.backend == "opencl"
        and info.platform_index is not None
        and info.device_index is not None
    ):
        cur_chunk = max(1, min(n_e, e_chunk))
        try:
            import pyopencl as cl

            ctx, queue, kern, dev_lock = _get_opencl_muslice_kernel(info.platform_index, info.device_index)
            mf = cl.mem_flags
            with dev_lock:
                d_t = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=t_arr)
                pos = 0
                while pos < n_e:
                    end = min(n_e, pos + cur_chunk)
                    m = end - pos
                    try:
                        ts_c = np.empty((m, n_t), dtype=np.float64)
                        tt_c = np.empty((m, n_t), dtype=np.float64)
                        fm_c = np.empty((m, n_t), dtype=np.float64)
                        d_mue = cl.Buffer(
                            ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(mu_eff[pos:end])
                        )
                        d_emo = cl.Buffer(
                            ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(exp_neg_mo[pos:end])
                        )
                        d_ts = cl.Buffer(ctx, mf.WRITE_ONLY, ts_c.nbytes)
                        d_tt = cl.Buffer(ctx, mf.WRITE_ONLY, tt_c.nbytes)
                        d_fm = cl.Buffer(ctx, mf.WRITE_ONLY, fm_c.nbytes)
                        tot = m * n_t
                        block = 128
                        gsize = ((tot + block - 1) // block) * block
                        kern(
                            queue,
                            (gsize,),
                            (block,),
                            d_mue,
                            d_emo,
                            d_t,
                            np.float64(tilt_factor),
                            np.int32(m),
                            np.int32(n_t),
                            d_ts,
                            d_tt,
                            d_fm,
                        )
                        cl.enqueue_copy(queue, ts_c, d_ts)
                        cl.enqueue_copy(queue, tt_c, d_tt)
                        cl.enqueue_copy(queue, fm_c, d_fm).wait()
                        tr_sample[pos:end] = ts_c
                        tr_total[pos:end] = tt_c
                        fom_map[pos:end] = fm_c
                        pos = end
                    except Exception as exc:
                        if _is_oom_error(exc):
                            if cur_chunk > 1:
                                cur_chunk = max(1, cur_chunk // 2)
                                continue
                            warnings.warn(
                                f"OpenCL transmission map OOM at chunk=1 ({exc}); falling back to CPU.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            done_gpu = False
                            break
                        raise
                else:
                    done_gpu = True
        except Exception as exc:
            if pref == "opencl" and not _is_oom_error(exc):
                raise
            warnings.warn(
                f"OpenCL transmission map failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            done_gpu = False

    if not done_gpu:
        mut_s = mu_eff[:, None] * t_arr[None, :]
        tr_sample = np.exp(-mut_s)
        tr_total = np.exp(-(mut_s + mut_other[:, None]))
        fom_map = (t_arr[None, :] * tilt_factor) * tr_total

    used_info = info if done_gpu else GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    target_mut_val = -math.log(target_tr)
    if target_scope_total:
        needed = target_mut_val - mut_other
        opt_t = np.where(needed > 0.0, needed / mu_eff, np.nan)
    else:
        opt_t = np.full(n_e, target_mut_val, dtype=np.float64) / mu_eff

    fom_opt_t = 1.0 / mu_eff
    return {
        "energies_keV": e_arr,
        "thicknesses_mm": t_arr,
        "mu_over_rho_cm2_g": mu_over_rho,
        "mu_per_mm": mu_mm,
        "mu_eff_per_mm": mu_eff,
        "mut_other": mut_other,
        "transmission_sample": tr_sample,
        "transmission_total": tr_total,
        "scattering_fom": fom_map,
        "optimal_thickness_mm": opt_t,
        "fom_optimal_thickness_mm": fom_opt_t,
        "backend": used_info.backend,
        "device_name": used_info.device_name,
    }


def evaluate_composition_thickness_sweep_gpu(
    compositions_w_mass: Sequence[Mapping[str, float]],
    densities_g_cm3: Sequence[float] | np.ndarray,
    energies_keV: Sequence[float] | np.ndarray,
    *,
    target_transmission: float = 0.5,
    incident_angle_deg: float = 0.0,
    kind: str = "total",
    source: str = "elam",
    device: str | None = None,
) -> dict[str, Any]:
    """Batched GPU optimal thickness & linear attenuation sweep across ``M`` alloy compositions x ``N_E`` energies."""
    pref = resolve_device_preference(device)
    if not compositions_w_mass:
        raise ValueError("compositions_w_mass must be non-empty.")
    rhos = np.ascontiguousarray(densities_g_cm3, dtype=np.float64)
    if rhos.shape != (len(compositions_w_mass),) or np.any(~np.isfinite(rhos)) or np.any(rhos <= 0.0):
        raise ValueError("densities_g_cm3 must be positive finite array matching compositions_w_mass.")
    e_arr = np.ascontiguousarray(energies_keV, dtype=np.float64)
    if e_arr.ndim != 1 or e_arr.size == 0 or np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
        raise ValueError("energies_keV must be a 1D positive finite array.")
    target_tr, tilt_factor = _validate_target_and_tilt(target_transmission, incident_angle_deg)

    normed_comps = [_normalize_w_mass(comp, label=f"composition {m}") for m, comp in enumerate(compositions_w_mass)]
    all_syms = sorted({sym for syms, _ in normed_comps for sym in syms})
    sym_idx = {s: i for i, s in enumerate(all_syms)}
    M = len(compositions_w_mass)
    W = np.zeros((M, len(all_syms)), dtype=np.float64)
    for m, (syms, weights) in enumerate(normed_comps):
        for s, w in zip(syms, weights, strict=True):
            W[m, sym_idx[s]] = float(w)

    elem_tab = mu_over_rho_elements_grid_cm2_g(all_syms, e_arr, kind=kind, source=source)  # (S, N_E)
    info = get_gpu_backend(device, require_fp64=True)
    target_mut = -math.log(target_tr)
    n_e = e_arr.size

    if info.backend == "cupy" and (M * n_e >= 1024 or pref == "cupy"):
        mu_rho_out = np.empty((M, n_e), dtype=np.float64)
        mu_eff_out = np.empty((M, n_e), dtype=np.float64)
        opt_t_out = np.empty((M, n_e), dtype=np.float64)
        bytes_per_m = max(256, (len(all_syms) + 3 * n_e) * 8)
        m_chunk = estimate_vram_batch_size(bytes_per_m, device=device, min_batch=16, max_batch=32768)
        cur_chunk = max(1, min(M, m_chunk))
        done_gpu = False
        try:
            import cupy as cp

            gtab = cp.asarray(elem_tab)
            pos = 0
            while pos < M:
                end = min(M, pos + cur_chunk)
                try:
                    gw = cp.asarray(W[pos:end])
                    grho = cp.asarray(rhos[pos:end])[:, None]
                    mu_rho = gw @ gtab  # (m, N_E)
                    mu_eff = mu_rho * grho * (CM_PER_MM * tilt_factor)
                    opt_t = target_mut / mu_eff
                    mu_rho_out[pos:end] = cp.asnumpy(mu_rho)
                    mu_eff_out[pos:end] = cp.asnumpy(mu_eff)
                    opt_t_out[pos:end] = cp.asnumpy(opt_t)
                    pos = end
                except Exception as exc:
                    if _is_oom_error(exc):
                        _free_cupy_pool(cp)
                        if cur_chunk > 1:
                            cur_chunk = max(1, cur_chunk // 2)
                            continue
                        warnings.warn(
                            f"CuPy composition sweep OOM at chunk=1 ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        done_gpu = False
                        break
                    raise
            else:
                done_gpu = True
        except Exception as exc:
            if _is_oom_error(exc):
                try:
                    import cupy as cp_mod

                    _free_cupy_pool(cp_mod)
                except Exception:
                    pass
                warnings.warn(
                    f"CuPy composition sweep OOM ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                done_gpu = False
            elif pref == "cupy":
                raise
            else:
                warnings.warn(
                    f"CuPy composition sweep failed ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                done_gpu = False

        if done_gpu:
            return {
                "mu_over_rho_cm2_g": mu_rho_out,
                "mu_eff_per_mm": mu_eff_out,
                "optimal_thickness_mm": opt_t_out,
                "backend": info.backend,
                "device_name": info.device_name,
            }
    elif pref == "opencl":
        warnings.warn(
            "OpenCL kernel not implemented for composition-thickness sweep; falling back to CPU.",
            RuntimeWarning,
            stacklevel=2,
        )

    mu_rho_np = W @ elem_tab
    mu_eff_np = mu_rho_np * rhos[:, None] * (CM_PER_MM * tilt_factor)
    cpu_info = GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    return {
        "mu_over_rho_cm2_g": mu_rho_np,
        "mu_eff_per_mm": mu_eff_np,
        "optimal_thickness_mm": target_mut / mu_eff_np,
        "backend": cpu_info.backend,
        "device_name": cpu_info.device_name,
    }
