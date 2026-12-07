"""End-to-end GPU vs CPU benchmark suite for MuSlice on discrete NVIDIA RTX / OpenCL / CPU."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from muslice.app import transmission_map_2d  # noqa: E402
from muslice.gpu_backend import (  # noqa: E402
    evaluate_composition_thickness_sweep_gpu,
    evaluate_transmission_map_gpu,
    get_gpu_backend,
    resolve_device_preference,
)

_GPU_DLL_TOKENS = (
    "nvcuda",
    "cudart",
    "nvrtc",
    "cublas",
    "curand",
    "cusolver",
    "cufft",
    "opencl",
)


@dataclass
class BenchmarkRecord:
    workload: str
    requested_device: str
    resolved_backend: str
    device_name: str
    repeats: int
    mean_ms: float
    median_ms: float
    min_ms: float
    std_ms: float
    speedup_vs_cpu: float
    vram_used_mib: float | None
    vram_pool_total_mib: float | None
    max_abs_err: float
    max_rel_err: float
    parity_ok: bool
    note: str = ""


def _list_loaded_gpu_dlls() -> list[str]:
    dlls: list[str] = []
    if sys.platform == "win32":
        from ctypes import wintypes

        psapi = ctypes.WinDLL("psapi")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.EnumProcessModulesEx.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.HMODULE),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.DWORD,
        ]
        psapi.EnumProcessModulesEx.restype = wintypes.BOOL
        psapi.GetModuleFileNameExW.argtypes = [
            wintypes.HANDLE,
            wintypes.HMODULE,
            wintypes.LPWSTR,
            wintypes.DWORD,
        ]
        psapi.GetModuleFileNameExW.restype = wintypes.DWORD

        proc = k32.GetCurrentProcess()
        arr_t = wintypes.HMODULE * 2048
        mods = arr_t()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(proc, mods, ctypes.sizeof(mods), ctypes.byref(needed), 0x03):
            raise RuntimeError("EnumProcessModulesEx failed while inspecting loaded GPU DLLs")
        count = min(2048, needed.value // ctypes.sizeof(wintypes.HMODULE))
        buf = ctypes.create_unicode_buffer(512)
        for idx in range(count):
            if psapi.GetModuleFileNameExW(proc, mods[idx], buf, 512):
                name = buf.value.lower()
                if any(tok in name for tok in _GPU_DLL_TOKENS):
                    dlls.append(buf.value)
    return dlls


def _sync_if_cupy(resolved_backend: str) -> None:
    if resolved_backend == "cupy":
        import cupy as cp

        cp.cuda.Stream.null.synchronize()


def _vram_stats(resolved_backend: str) -> tuple[float | None, float | None]:
    if resolved_backend != "cupy":
        return None, None
    import cupy as cp

    pool = cp.get_default_memory_pool()
    return pool.used_bytes() / (1024.0**2), pool.total_bytes() / (1024.0**2)


def _err_metrics(arr: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    diff = np.abs(arr - ref)
    finite_diff = diff[np.isfinite(diff)]
    max_abs = float(np.max(finite_diff)) if finite_diff.size else 0.0
    mask = np.isfinite(diff) & np.isfinite(ref) & (np.abs(ref) > 1e-12)
    max_rel = float(np.max(diff[mask] / np.abs(ref[mask]))) if np.any(mask) else 0.0
    return max_abs, max_rel


def _summarize_times(times_s: list[float]) -> tuple[float, float, float, float]:
    ms = np.asarray(times_s, dtype=np.float64) * 1000.0
    return (
        float(np.mean(ms)),
        float(np.median(ms)),
        float(np.min(ms)),
        float(np.std(ms, ddof=1)) if ms.size > 1 else 0.0,
    )


def _run_workload_a(dev: str) -> tuple[dict[str, np.ndarray], str, str, str]:
    energies = np.linspace(25.0, 120.0, 512, dtype=np.float64)
    thicknesses = np.linspace(0.02, 5.0, 1024, dtype=np.float64)
    mu_override = np.ascontiguousarray(0.25 + 40.0 / (energies**1.5), dtype=np.float64)

    res = evaluate_transmission_map_gpu(
        energies,
        thicknesses,
        mu_per_mm_override=mu_override,
        incident_angle_deg=15.0,
        target_transmission=0.5,
        device=dev,
    )
    resolved = str(res["backend"])
    _sync_if_cupy(resolved)
    out = {
        "transmission_sample": np.asarray(res["transmission_sample"], dtype=np.float64),
        "transmission_total": np.asarray(res["transmission_total"], dtype=np.float64),
        "scattering_fom": np.asarray(res["scattering_fom"], dtype=np.float64),
        "optimal_thickness_mm": np.asarray(res["optimal_thickness_mm"], dtype=np.float64),
    }
    return out, resolved, str(res["device_name"]), ""


def _run_workload_b(dev: str) -> tuple[dict[str, np.ndarray], str, str, str]:
    energies = np.linspace(25.0, 120.0, 512, dtype=np.float64)
    thicknesses = np.linspace(0.02, 5.0, 1024, dtype=np.float64)
    w_ti2448 = {"Ti": 0.64, "Nb": 0.24, "Zr": 0.04, "Sn": 0.08}
    rho = 5.5
    layers = [
        {
            "w_mass": {"C": 0.6911, "H": 0.0264, "N": 0.0733, "O": 0.2092},
            "density_g_cm3": 1.42,
            "thickness_mm": 0.2,
        },
        {
            "w_mass": {"N": 0.755, "O": 0.232, "Ar": 0.013},
            "density_g_cm3": 0.0012,
            "thickness_mm": 100.0,
        },
        {
            "w_mass": {"Be": 1.0},
            "density_g_cm3": 1.848,
            "thickness_mm": 0.5,
        },
    ]

    res = transmission_map_2d(
        energies,
        thicknesses,
        w_ti2448,
        rho,
        incident_angle_deg=15.0,
        stack_layers=layers,
        target_transmission=0.5,
        target_scope_total=True,
        device=dev,
    )
    resolved = str(res["backend"])
    _sync_if_cupy(resolved)
    out = {
        "mu_eff_per_mm": np.asarray(res["mu_eff_per_mm"], dtype=np.float64),
        "transmission_sample": np.asarray(res["transmission_sample"], dtype=np.float64),
        "transmission_total": np.asarray(res["transmission_total"], dtype=np.float64),
        "scattering_fom": np.asarray(res["scattering_fom"], dtype=np.float64),
        "optimal_thickness_mm": np.asarray(res["optimal_thickness_mm"], dtype=np.float64),
    }
    return out, resolved, str(res["device_name"]), ""


def _run_workload_c(dev: str) -> tuple[dict[str, np.ndarray], str, str, str]:
    rng = np.random.default_rng(2026)
    elems = ("Ti", "Nb", "Zr", "Sn", "Al", "V", "Fe", "Cr", "Ni")
    m_alloys = 512
    raw_w = rng.uniform(0.05, 1.0, size=(m_alloys, len(elems)))
    raw_w /= np.sum(raw_w, axis=1, keepdims=True)
    comps = [{el: float(raw_w[i, j]) for j, el in enumerate(elems)} for i in range(m_alloys)]
    rhos = rng.uniform(4.4, 8.5, size=m_alloys)
    energies = np.linspace(25.0, 120.0, 512, dtype=np.float64)

    res = evaluate_composition_thickness_sweep_gpu(
        comps,
        rhos,
        energies,
        target_transmission=0.5,
        incident_angle_deg=15.0,
        device=dev,
    )
    resolved = str(res["backend"])
    _sync_if_cupy(resolved)
    note = "opencl fallback to cpu (no OpenCL sweep kernel)" if (dev == "opencl" and resolved == "cpu") else ""
    out = {
        "mu_over_rho_cm2_g": np.asarray(res["mu_over_rho_cm2_g"], dtype=np.float64),
        "mu_eff_per_mm": np.asarray(res["mu_eff_per_mm"], dtype=np.float64),
        "optimal_thickness_mm": np.asarray(res["optimal_thickness_mm"], dtype=np.float64),
    }
    return out, resolved, str(res["device_name"]), note


def benchmark_workload(
    name: str,
    runner: Any,
    devices: list[str],
    repeats: int,
    rtol: float,
    atol: float,
) -> list[BenchmarkRecord]:
    raw_results: dict[
        str, tuple[list[float], dict[str, np.ndarray], str, str, float | None, float | None, str]
    ] = {}
    for dev in devices:
        info_req = get_gpu_backend(dev, require_fp64=True)
        if info_req.backend == "cupy":
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()

        # Warmup
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _out_w, resolved_backend, dev_name, note = runner(dev)

        times: list[float] = []
        last_out: dict[str, np.ndarray] = {}
        max_pool_used: float | None = None
        max_pool_total: float | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                last_out, resolved_backend, dev_name, note = runner(dev)
            dt = time.perf_counter() - t0
            times.append(dt)
            u_mib, tot_mib = _vram_stats(resolved_backend)
            if u_mib is not None:
                max_pool_used = u_mib if max_pool_used is None else max(max_pool_used, u_mib)
            if tot_mib is not None:
                max_pool_total = tot_mib if max_pool_total is None else max(max_pool_total, tot_mib)

        raw_results[dev] = (times, last_out, resolved_backend, dev_name, max_pool_used, max_pool_total, note)

    if "cpu" not in raw_results:
        cpu_out, _, _, _ = runner("cpu")
        cpu_median_ms = float("nan")
    else:
        cpu_times, cpu_out, *_ = raw_results["cpu"]
        cpu_median_ms = _summarize_times(cpu_times)[1]

    records: list[BenchmarkRecord] = []
    for dev in devices:
        times, out, resolved_backend, dev_name, v_used, v_tot, note = raw_results[dev]
        mean_ms, median_ms, min_ms, std_ms = _summarize_times(times)
        max_abs = 0.0
        max_rel = 0.0
        parity_ok = True
        for key, arr in out.items():
            ref = cpu_out[key]
            a_err, r_err = _err_metrics(arr, ref)
            max_abs = max(max_abs, a_err)
            max_rel = max(max_rel, r_err)
            if not np.allclose(arr, ref, rtol=rtol, atol=atol, equal_nan=True):
                parity_ok = False
        speedup = (
            (cpu_median_ms / median_ms)
            if (np.isfinite(cpu_median_ms) and median_ms > 0.0)
            else float("nan")
        )
        records.append(
            BenchmarkRecord(
                workload=name,
                requested_device=dev,
                resolved_backend=resolved_backend,
                device_name=dev_name,
                repeats=repeats,
                mean_ms=mean_ms,
                median_ms=median_ms,
                min_ms=min_ms,
                std_ms=std_ms,
                speedup_vs_cpu=speedup,
                vram_used_mib=v_used,
                vram_pool_total_mib=v_tot,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                parity_ok=parity_ok,
                note=note,
            )
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MuSlice E2E GPU vs CPU benchmark suite.")
    parser.add_argument(
        "--repeats", type=int, default=5, help="Timed repetitions per workload/device (default: 5)"
    )
    parser.add_argument(
        "--devices",
        default="cupy,opencl,cpu",
        help="Comma-separated devices to benchmark (e.g. cupy,opencl,cpu or cpu)",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON benchmark report")
    args = parser.parse_args(argv)

    if int(args.repeats) < 1:
        raise ValueError("--repeats must be >= 1")

    requested = [tok.strip() for tok in str(args.devices).split(",") if tok.strip()]
    if not requested:
        raise ValueError("--devices must contain at least one device token")

    env_pref = resolve_device_preference(None)
    if env_pref == "cpu":
        devices = ["cpu"]
    else:
        devices = [resolve_device_preference(d) for d in requested]
    devices = list(dict.fromkeys(devices))

    all_records: list[BenchmarkRecord] = []
    all_records.extend(
        benchmark_workload(
            "A_transmission_map_512x1024_override",
            _run_workload_a,
            devices,
            int(args.repeats),
            rtol=1e-13,
            atol=1e-14,
        )
    )
    all_records.extend(
        benchmark_workload(
            "B_transmission_map_512x1024_e2e_stack",
            _run_workload_b,
            devices,
            int(args.repeats),
            rtol=1e-13,
            atol=1e-14,
        )
    )
    all_records.extend(
        benchmark_workload(
            "C_composition_sweep_M512_NE512",
            _run_workload_c,
            devices,
            int(args.repeats),
            rtol=1e-13,
            atol=1e-14,
        )
    )

    loaded_dlls = _list_loaded_gpu_dlls()
    print(f"MuSlice GPU/CPU Benchmark (repeats={args.repeats}, devices={devices})")
    print(f"SYNRAD_GPU={os.environ.get('SYNRAD_GPU', '<unset>')}")
    print(f"LOADED_GPU_DLLS={loaded_dlls}")
    print("-" * 138)
    header = (
        f"{'Workload':38} | {'Req':6} | {'Resolved':8} | {'Median(ms)':10} | {'Mean(ms)':9} | "
        f"{'Speedup':7} | {'VRAM(MiB)':9} | {'MaxAbsErr':10} | {'MaxRelErr':10} | {'Parity':6} | Note"
    )
    print(header)
    print("-" * 138)
    for rec in all_records:
        vram_str = (
            f"{rec.vram_pool_total_mib:9.2f}" if rec.vram_pool_total_mib is not None else "      n/a"
        )
        sp_str = f"{rec.speedup_vs_cpu:6.2f}x" if np.isfinite(rec.speedup_vs_cpu) else "    n/a"
        print(
            f"{rec.workload:38} | {rec.requested_device:6} | {rec.resolved_backend:8} | "
            f"{rec.median_ms:10.3f} | {rec.mean_ms:9.3f} | {sp_str:>7} | {vram_str} | "
            f"{rec.max_abs_err:10.2e} | {rec.max_rel_err:10.2e} | {str(rec.parity_ok):6} | {rec.note}"
        )

    if args.json_out:
        payload = {
            "repeats": int(args.repeats),
            "devices": devices,
            "loaded_gpu_dlls": loaded_dlls,
            "records": [asdict(r) for r in all_records],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if all(r.parity_ok for r in all_records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
