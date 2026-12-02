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
_AUTO_TOKENS = frozenset({"", "1", "true", "yes", "on", "auto", "gpu"})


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
    if token in {"cuda", "cupy"}:
        return "cupy"
    if token in {"opencl", "cl"}:
        return "opencl"
    return "auto"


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
) -> tuple[int, int, GPUBackendInfo] | None:
    if platforms is None:
        try:
            import pyopencl as cl

            platforms = list(cl.get_platforms())
            gpu_type = cl.device_type.GPU
        except Exception:
            return None
    else:
        gpu_type = None

    candidates: list[tuple[tuple[int, int, int, int, int], int, int, GPUBackendInfo]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = plat.get_devices(device_type=gpu_type) if gpu_type is not None else plat.get_devices()
        except Exception:
            try:
                devs = plat.get_devices()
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


def _probe_cupy() -> GPUBackendInfo | None:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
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
    except Exception:
        return None


def get_gpu_backend(device: str | None = None, *, require_fp64: bool = True) -> GPUBackendInfo:
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    if pref in {"auto", "cupy"}:
        cu = _probe_cupy()
        if cu is not None:
            return cu
        if pref == "cupy":
            return GPUBackendInfo(backend="cpu", device_name="CPU fallback (CuPy unavailable)")
    if pref in {"auto", "opencl"}:
        cl_sel = select_opencl_device(require_fp64=require_fp64)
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

_OPENCL_CACHE: dict[tuple[int, int], tuple[Any, Any, Any]] = {}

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


def _get_opencl_muslice_kernel(plat_idx: int, dev_idx: int) -> tuple[Any, Any, Any]:
    key = (plat_idx, dev_idx)
    if key in _OPENCL_CACHE:
        return _OPENCL_CACHE[key]
    import pyopencl as cl

    plat = cl.get_platforms()[plat_idx]
    dev = plat.get_devices(device_type=cl.device_type.GPU)[dev_idx]
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prg = cl.Program(ctx, _OPENCL_MUSLICE_SRC).build()
        kern = cl.Kernel(prg, "beer_lambert_map_2d_f64")
    _OPENCL_CACHE[key] = (ctx, queue, kern)
    return ctx, queue, kern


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
    e_arr = np.asarray(energies_keV, dtype=np.float64)
    t_arr = np.asarray(thicknesses_mm, dtype=np.float64)
    if e_arr.ndim != 1 or e_arr.size == 0 or np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
        raise ValueError("energies_keV must be a 1D positive finite array.")
    if t_arr.ndim != 1 or t_arr.size == 0 or np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
        raise ValueError("thicknesses_mm must be a 1D non-negative finite array.")
    if not (0.0 < float(target_transmission) < 1.0):
        raise ValueError("target_transmission must be strictly between 0 and 1.")

    cos_tilt = math.cos(math.radians(float(incident_angle_deg)))
    if cos_tilt <= 0.0:
        raise ValueError("incident_angle_deg too large (cos <= 0).")
    tilt_factor = 1.0 / cos_tilt

    n_e = e_arr.size
    n_t = t_arr.size

    if mu_per_mm_override is not None:
        mu_mm = np.asarray(mu_per_mm_override, dtype=np.float64)
        if mu_mm.shape != (n_e,) or np.any(~np.isfinite(mu_mm)) or np.any(mu_mm <= 0.0):
            raise ValueError("mu_per_mm_override must be positive finite array matching energies_keV.")
        mu_over_rho = np.full(n_e, np.nan, dtype=np.float64)
    else:
        if not w_mass or density_g_cm3 is None or float(density_g_cm3) <= 0.0:
            raise ValueError("Provide (w_mass and positive density_g_cm3) or mu_per_mm_override.")
        total_w = sum(float(v) for v in w_mass.values())
        if total_w <= 0.0:
            raise ValueError("w_mass sum must be positive.")
        syms = list(w_mass.keys())
        weights = np.array([float(w_mass[s]) / total_w for s in syms], dtype=np.float64)
        elem_table = mu_over_rho_elements_grid_cm2_g(syms, e_arr, kind=kind, source=source)
        mu_over_rho = weights @ elem_table
        mu_mm = mu_over_rho * float(density_g_cm3) * CM_PER_MM

    mu_eff = mu_mm * tilt_factor

    mut_other = np.zeros(n_e, dtype=np.float64)
    if stack_layers:
        for layer in stack_layers:
            l_t = float(layer.get("thickness_mm", layer.get("t_mm", 0.0)) or 0.0)
            l_rho = float(layer.get("density_g_cm3", layer.get("rho", 0.0)) or 0.0)
            if l_t <= 0.0 or l_rho <= 0.0:
                continue
            if "mu_per_mm" in layer and layer["mu_per_mm"] is not None:
                mut_other += np.asarray(layer["mu_per_mm"], dtype=np.float64) * l_t
            elif "w_mass" in layer and layer["w_mass"]:
                lw = layer["w_mass"]
                lsyms = list(lw.keys())
                lsum = sum(float(v) for v in lw.values())
                lweights = np.array([float(lw[s]) / lsum for s in lsyms], dtype=np.float64)
                ltab = mu_over_rho_elements_grid_cm2_g(lsyms, e_arr, kind=kind, source=source)
                mut_other += (lweights @ ltab) * l_rho * CM_PER_MM * l_t

    info = get_gpu_backend(device, require_fp64=True)
    bytes_per_e = max(256, n_t * 8 * 4)
    e_chunk = estimate_vram_batch_size(bytes_per_e, device=device, min_batch=16, max_batch=32768)
    exp_neg_mo = np.exp(-mut_other)

    tr_sample = np.empty((n_e, n_t), dtype=np.float64)
    tr_total = np.empty((n_e, n_t), dtype=np.float64)
    fom_map = np.empty((n_e, n_t), dtype=np.float64)
    done_gpu = False

    if info.backend == "cupy" and (n_e * n_t >= 2048):
        try:
            import cupy as cp

            kern_cu = _get_cupy_map_kernel()
            g_t = cp.asarray(t_arr)[None, :]  # (1, n_t)
            pos = 0
            cur_chunk = e_chunk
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
                except cp.cuda.memory.OutOfMemoryError:
                    cp.get_default_memory_pool().free_all_blocks()
                    if cur_chunk <= 4:
                        raise
                    cur_chunk = max(4, cur_chunk // 2)
            done_gpu = True
        except Exception:
            done_gpu = False

    if (
        (not done_gpu)
        and info.backend == "opencl"
        and (n_e * n_t >= 2048)
        and info.platform_index is not None
        and info.device_index is not None
    ):
        try:
            import pyopencl as cl

            ctx, queue, kern = _get_opencl_muslice_kernel(info.platform_index, info.device_index)
            mf = cl.mem_flags
            d_t = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(t_arr))
            for pos in range(0, n_e, e_chunk):
                end = min(n_e, pos + e_chunk)
                m = end - pos
                ts_c = np.empty((m, n_t), dtype=np.float64)
                tt_c = np.empty((m, n_t), dtype=np.float64)
                fm_c = np.empty((m, n_t), dtype=np.float64)
                d_mue = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(mu_eff[pos:end]))
                d_emo = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(exp_neg_mo[pos:end]))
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
            done_gpu = True
        except Exception:
            done_gpu = False

    if not done_gpu:
        mut_s = mu_eff[:, None] * t_arr[None, :]
        tr_sample = np.exp(-mut_s)
        tr_total = np.exp(-(mut_s + mut_other[:, None]))
        fom_map = (t_arr[None, :] * tilt_factor) * tr_total

    target_mut_val = -math.log(float(target_transmission))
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
        "backend": info.backend,
        "device_name": info.device_name,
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
    if not compositions_w_mass:
        raise ValueError("compositions_w_mass must be non-empty.")
    rhos = np.asarray(densities_g_cm3, dtype=np.float64)
    if rhos.shape != (len(compositions_w_mass),) or np.any(~np.isfinite(rhos)) or np.any(rhos <= 0.0):
        raise ValueError("densities_g_cm3 must be positive finite array matching compositions_w_mass.")
    e_arr = np.asarray(energies_keV, dtype=np.float64)
    if not (0.0 < float(target_transmission) < 1.0):
        raise ValueError("target_transmission must be strictly between 0 and 1.")
    cos_tilt = math.cos(math.radians(float(incident_angle_deg)))
    if cos_tilt <= 0.0:
        raise ValueError("incident_angle_deg too large.")
    tilt_factor = 1.0 / cos_tilt

    all_syms = sorted({sym for comp in compositions_w_mass for sym in comp.keys()})
    sym_idx = {s: i for i, s in enumerate(all_syms)}
    M = len(compositions_w_mass)
    W = np.zeros((M, len(all_syms)), dtype=np.float64)
    for m, comp in enumerate(compositions_w_mass):
        tot = sum(float(v) for v in comp.values())
        if tot <= 0.0:
            raise ValueError(f"composition {m} sum must be positive.")
        for s, v in comp.items():
            W[m, sym_idx[s]] = float(v) / tot

    elem_tab = mu_over_rho_elements_grid_cm2_g(all_syms, e_arr, kind=kind, source=source)  # (S, N_E)
    info = get_gpu_backend(device, require_fp64=True)
    target_mut = -math.log(float(target_transmission))

    if info.backend == "cupy" and (M * e_arr.size >= 1024):
        try:
            import cupy as cp

            gw = cp.asarray(W)
            gtab = cp.asarray(elem_tab)
            grho = cp.asarray(rhos)[:, None]
            mu_rho = gw @ gtab  # (M, N_E)
            mu_eff = mu_rho * grho * (CM_PER_MM * tilt_factor)
            opt_t = target_mut / mu_eff
            return {
                "mu_over_rho_cm2_g": cp.asnumpy(mu_rho),
                "mu_eff_per_mm": cp.asnumpy(mu_eff),
                "optimal_thickness_mm": cp.asnumpy(opt_t),
                "backend": info.backend,
                "device_name": info.device_name,
            }
        except Exception:
            pass

    mu_rho_np = W @ elem_tab
    mu_eff_np = mu_rho_np * rhos[:, None] * (CM_PER_MM * tilt_factor)
    return {
        "mu_over_rho_cm2_g": mu_rho_np,
        "mu_eff_per_mm": mu_eff_np,
        "optimal_thickness_mm": target_mut / mu_eff_np,
        "backend": info.backend,
        "device_name": info.device_name,
    }
