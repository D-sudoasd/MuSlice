# -*- coding: utf-8 -*-
"""GPU acceleration unit & numerical equivalence tests for MuSlice."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import muslice
from muslice import (
    device_context,
    evaluate_composition_thickness_sweep_gpu,
    evaluate_transmission_map_gpu,
    get_gpu_backend,
)
from muslice.app import (
    linear_mu_per_mm,
    main,
    mu_over_rho_mix_cm2_g,
    norm_mass_fractions_from_percent,
    thickness_for_transmission,
    transmission_map_2d,
)
from muslice.gpu_backend import select_opencl_device
from muslice.session_io import SESSION_SCHEMA


def test_session_schema_and_package_exports_preserved() -> None:
    assert SESSION_SCHEMA == 1
    assert hasattr(muslice, "__version__")
    assert hasattr(muslice, "evaluate_transmission_map_gpu")


def test_opencl_ranking_avoids_gfx1036_unified_igpu() -> None:
    igpu = SimpleNamespace(
        name="gfx1036",
        vendor_id=0x1002,
        host_unified_memory=True,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    rtx = SimpleNamespace(
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor_id=0x10DE,
        host_unified_memory=False,
        max_compute_units=36,
        global_mem_size=int(15.90 * 1024**3),
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    p_amd = SimpleNamespace(name="AMD Accelerated Parallel Processing", get_devices=lambda *a, **k: [igpu])
    p_nv = SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda *a, **k: [rtx])

    sel = select_opencl_device(require_fp64=True, platforms=[p_amd, p_nv])
    assert sel is not None
    assert (sel[0], sel[1]) == (1, 0)
    assert "RTX 5060 TI" in sel[2].device_name.upper()
    assert not sel[2].host_unified_memory


def test_default_gpu_selection_and_cli_check_backend(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("MUSLICE_DEVICE", raising=False)
    monkeypatch.delenv("SYNRAD_GPU", raising=False)

    info = get_gpu_backend()
    assert info.backend in {"cupy", "opencl", "cpu"}
    if info.backend != "cpu":
        assert "GFX1036" not in info.device_name.upper()
        assert not info.host_unified_memory

    rc = main(["--no-gpu", "--check-backend"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "cpu"


def test_dense_2d_beer_lambert_transmission_and_optimal_thickness_map_equivalence() -> None:
    w_ti2448 = norm_mass_fractions_from_percent([("Ti", 64.0), ("Nb", 24.0), ("Zr", 4.0), ("Sn", 8.0)])
    rho = 5.5
    energies = np.linspace(25.0, 120.0, 96)
    thicknesses = np.linspace(0.02, 5.0, 128)
    layers = [
        {"w_mass": {"Si": 0.4674, "O": 0.5326}, "density_g_cm3": 2.20, "thickness_mm": 0.2},
        {"w_mass": {"Be": 1.0}, "density_g_cm3": 1.848, "thickness_mm": 0.5},
    ]

    map_auto = transmission_map_2d(
        energies,
        thicknesses,
        w_ti2448,
        rho,
        incident_angle_deg=15.0,
        stack_layers=layers,
        target_transmission=0.5,
        target_scope_total=True,
        device="auto",
    )
    map_cl = evaluate_transmission_map_gpu(
        energies,
        thicknesses,
        w_mass=w_ti2448,
        density_g_cm3=rho,
        incident_angle_deg=15.0,
        stack_layers=layers,
        target_transmission=0.5,
        target_scope_total=True,
        device="opencl",
    )
    map_cpu = evaluate_transmission_map_gpu(
        energies,
        thicknesses,
        w_mass=w_ti2448,
        density_g_cm3=rho,
        incident_angle_deg=15.0,
        stack_layers=layers,
        target_transmission=0.5,
        target_scope_total=True,
        device="cpu",
    )

    for key in (
        "mu_eff_per_mm",
        "transmission_sample",
        "transmission_total",
        "scattering_fom",
        "optimal_thickness_mm",
        "fom_optimal_thickness_mm",
    ):
        np.testing.assert_allclose(map_auto[key], map_cpu[key], rtol=1e-13, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(map_cl[key], map_cpu[key], rtol=1e-13, atol=1e-14, equal_nan=True)

    # Verify scalar MuSlice oracle at E = 83 keV (zero tilt, sample-only)
    map_83 = evaluate_transmission_map_gpu(
        [83.0], [0.5, 1.0, 2.0], w_mass=w_ti2448, density_g_cm3=rho, target_transmission=0.5, device="auto"
    )
    mu_rho_83 = mu_over_rho_mix_cm2_g(w_ti2448, 83.0)
    mu_mm_83 = linear_mu_per_mm(mu_rho_83, rho)
    t_opt_83 = thickness_for_transmission(mu_mm_83, 0.5)
    assert map_83["optimal_thickness_mm"][0] == pytest.approx(t_opt_83, rel=1e-13)


def test_composition_thickness_sweep_gpu_matches_cpu() -> None:
    comps = [
        {"Ti": 0.64, "Nb": 0.24, "Zr": 0.04, "Sn": 0.08},
        {"Ti": 0.90, "Al": 0.06, "V": 0.04},
        {"Fe": 0.70, "Cr": 0.18, "Ni": 0.12},
    ] * 12  # 36 alloys
    rhos = [5.5, 4.43, 7.98] * 12
    energies = np.linspace(30.0, 110.0, 64)

    sw_gpu = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, target_transmission=0.5, device="auto")
    sw_cpu = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, target_transmission=0.5, device="cpu")
    np.testing.assert_allclose(sw_gpu["optimal_thickness_mm"], sw_cpu["optimal_thickness_mm"], rtol=1e-13, atol=1e-14)


def test_device_context_and_cpu_only_opencl_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSLICE_DEVICE", raising=False)
    monkeypatch.delenv("SYNRAD_GPU", raising=False)
    with device_context("cpu"):
        assert get_gpu_backend().backend == "cpu"

    class _CPUOnlyPlatform:
        name = "CPU OpenCL Runtime"

        def get_devices(self, device_type=None):
            if device_type is not None:
                raise RuntimeError("No GPU devices")
            return [
                SimpleNamespace(
                    name="CPU Device",
                    vendor_id=0x1022,
                    host_unified_memory=True,
                    max_compute_units=32,
                    global_mem_size=64 * 1024**3,
                    double_fp_config=63,
                    extensions="cl_khr_fp64",
                )
            ]

    fake_cl = SimpleNamespace(
        get_platforms=lambda: [_CPUOnlyPlatform()],
        device_type=SimpleNamespace(GPU=4),
    )
    import sys

    monkeypatch.setitem(sys.modules, "pyopencl", fake_cl)
    assert select_opencl_device(require_fp64=True) is None


def test_edge_cases_zero_thickness_single_element_views_and_validation_errors() -> None:
    # Zero thickness & 1x1 grid across available backends
    for dev in ("cupy", "opencl", "cpu"):
        res = evaluate_transmission_map_gpu(
            [80.0],
            [0.0],
            mu_per_mm_override=[0.42],
            target_transmission=0.5,
            device=dev,
        )
        assert res["transmission_sample"].shape == (1, 1)
        assert res["transmission_sample"][0, 0] == pytest.approx(1.0)
        assert res["transmission_total"][0, 0] == pytest.approx(1.0)
        assert res["scattering_fom"][0, 0] == pytest.approx(0.0)
        assert np.isfinite(res["optimal_thickness_mm"][0])

    # Non-contiguous, read-only, integer inputs match contiguous float64 CPU
    e_raw = np.array([30, 45, 60, 75, 90, 105], dtype=np.int32)[::-2]
    t_raw = np.linspace(0.0, 4.0, 20)[::-2]
    mu_raw = np.array([2.0, 1.5, 1.1, 0.9, 0.7, 0.5], dtype=np.float64)[::-2]
    e_raw.setflags(write=False)
    t_raw.setflags(write=False)
    mu_raw.setflags(write=False)

    res_auto = evaluate_transmission_map_gpu(
        e_raw,
        t_raw,
        mu_per_mm_override=mu_raw,
        stack_layers=[{"mu_per_mm": np.full(e_raw.size, 0.1), "thickness_mm": 0.5}],
        device="auto",
    )
    res_cpu = evaluate_transmission_map_gpu(
        np.ascontiguousarray(e_raw, dtype=np.float64),
        np.ascontiguousarray(t_raw, dtype=np.float64),
        mu_per_mm_override=np.ascontiguousarray(mu_raw, dtype=np.float64),
        stack_layers=[{"mu_per_mm": np.full(e_raw.size, 0.1), "thickness_mm": 0.5}],
        device="cpu",
    )
    np.testing.assert_allclose(res_auto["transmission_total"], res_cpu["transmission_total"], rtol=1e-13, atol=1e-14)
    assert np.all(res_auto["mut_other"] > 0.0)

    # Invalid inputs MUST raise ValueError (never swallowed by GPU fallback)
    for bad_kwargs in (
        {"energies_keV": [], "thicknesses_mm": [1.0], "mu_per_mm_override": []},
        {"energies_keV": [80.0], "thicknesses_mm": [], "mu_per_mm_override": [0.5]},
        {"energies_keV": [0.0], "thicknesses_mm": [1.0], "mu_per_mm_override": [0.5]},
        {"energies_keV": [np.nan], "thicknesses_mm": [1.0], "mu_per_mm_override": [0.5]},
        {"energies_keV": [80.0], "thicknesses_mm": [-0.1], "mu_per_mm_override": [0.5]},
        {"energies_keV": [80.0], "thicknesses_mm": [np.nan], "mu_per_mm_override": [0.5]},
        {"energies_keV": [80.0], "thicknesses_mm": [1.0], "mu_per_mm_override": [0.5], "target_transmission": np.nan},
        {"energies_keV": [80.0], "thicknesses_mm": [1.0], "mu_per_mm_override": [0.5], "incident_angle_deg": 90.0},
        {"energies_keV": [80.0], "thicknesses_mm": [1.0], "w_mass": {"Ti": np.nan}, "density_g_cm3": 4.5},
        {"energies_keV": [80.0], "thicknesses_mm": [1.0], "w_mass": {"Ti": -1.0, "Nb": 2.0}, "density_g_cm3": 4.5},
        {"energies_keV": [80.0], "thicknesses_mm": [1.0], "w_mass": {"Ti": 1.0}, "density_g_cm3": np.nan},
        {
            "energies_keV": [80.0],
            "thicknesses_mm": [1.0],
            "mu_per_mm_override": [0.5],
            "stack_layers": [{"w_mass": {"Be": 0.0}, "density_g_cm3": 1.85, "thickness_mm": 0.5}],
        },
        {
            "energies_keV": [80.0],
            "thicknesses_mm": [1.0],
            "mu_per_mm_override": [0.5],
            "stack_layers": [{"mu_per_mm": [0.1, 0.2], "thickness_mm": 0.5}],
        },
    ):
        with pytest.raises(ValueError):
            evaluate_transmission_map_gpu(**bad_kwargs, device="auto")

    with pytest.raises(ValueError):
        evaluate_composition_thickness_sweep_gpu([], [], [80.0])
    with pytest.raises(ValueError):
        evaluate_composition_thickness_sweep_gpu([{"Ti": 1.0}], [4.5], [0.0])
    with pytest.raises(ValueError):
        evaluate_composition_thickness_sweep_gpu([{"Ti": np.nan}], [4.5], [80.0])


def test_multithreaded_gpu_opencl_and_cupy_concurrency() -> None:
    energies = np.linspace(30.0, 120.0, 48)
    thicknesses = np.linspace(0.0, 3.0, 64)
    mu_base = 0.25 + 40.0 / (energies**1.5)

    def _worker(args: tuple[int, str]) -> tuple[np.ndarray, np.ndarray]:
        idx, dev = args
        scale = 1.0 + 0.05 * idx
        mu = mu_base * scale
        out = evaluate_transmission_map_gpu(
            energies,
            thicknesses,
            mu_per_mm_override=mu,
            incident_angle_deg=10.0,
            device=dev,
        )
        ref = evaluate_transmission_map_gpu(
            energies,
            thicknesses,
            mu_per_mm_override=mu,
            incident_angle_deg=10.0,
            device="cpu",
        )
        return out["scattering_fom"], ref["scattering_fom"]

    for dev in ("opencl", "cupy"):
        if get_gpu_backend(dev).backend != dev:
            continue
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, [(i, dev) for i in range(16)]))
        for got, expected in results:
            np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-14)


def test_explicit_device_token_validation_and_upfront_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from muslice.gpu_backend import resolve_device_preference

    for bad in ("", "   ", "tpu", "mps", "vulkan"):
        with pytest.raises(ValueError, match="Unsupported device preference"):
            resolve_device_preference(bad)
        with pytest.raises(ValueError, match="Unsupported device preference"):
            get_gpu_backend(bad)
        with pytest.raises(ValueError, match="Unsupported device preference"):
            with device_context(bad):
                pass
        # Must fail BEFORE early-exit size guards (1x1 / tiny arrays)
        with pytest.raises(ValueError, match="Unsupported device preference"):
            evaluate_transmission_map_gpu([80.0], [1.0], mu_per_mm_override=[0.5], device=bad)
        with pytest.raises(ValueError, match="Unsupported device preference"):
            transmission_map_2d([80.0], [1.0], {"Ti": 1.0}, 4.5, device=bad)
        with pytest.raises(ValueError, match="Unsupported device preference"):
            evaluate_composition_thickness_sweep_gpu([{"Ti": 1.0}], [4.5], [80.0], device=bad)
        if bad.strip():
            with monkeypatch.context() as m:
                m.setenv("MUSLICE_DEVICE", bad)
                with pytest.raises(ValueError, match="Unsupported device preference"):
                    evaluate_transmission_map_gpu([80.0], [1.0], mu_per_mm_override=[0.5])


def test_explicit_backend_propagates_non_oom_errors_and_auto_warns() -> None:
    from muslice.gpu_backend import GPUBackendInfo

    # 1. Explicit unavailable/failing backend in get_gpu_backend must raise RuntimeError (never silent CPU fallback)
    with patch("muslice.gpu_backend._probe_cupy", side_effect=RuntimeError("CUDA driver error")):
        with pytest.raises(RuntimeError, match="CUDA driver error"):
            get_gpu_backend("cupy")
        with pytest.raises(RuntimeError, match="CUDA driver error"):
            evaluate_transmission_map_gpu([80.0], [1.0], mu_per_mm_override=[0.5], device="cupy")

    with patch("muslice.gpu_backend.select_opencl_device", return_value=None):
        with pytest.raises(RuntimeError, match="OpenCL FP64 backend requested explicitly"):
            get_gpu_backend("opencl")
        with pytest.raises(RuntimeError, match="OpenCL FP64 backend requested explicitly"):
            evaluate_composition_thickness_sweep_gpu([{"Ti": 1.0}], [4.5], [80.0], device="opencl")

    # 2. Non-OOM errors (including TypeError, confirming no _VALIDATION_ERRORS bypass)
    #    propagate immediately on explicit cupy/opencl, and warn + fall back to CPU on auto.
    fake_cu = GPUBackendInfo(backend="cupy", device_name="FakeRTX", vram_free_bytes=8 * 1024**3)
    fake_cl = GPUBackendInfo(
        backend="opencl",
        device_name="FakeCL",
        platform_index=0,
        device_index=0,
        vram_free_bytes=8 * 1024**3,
    )
    energies = np.linspace(40.0, 100.0, 64)
    thicknesses = np.linspace(0.1, 2.0, 64)
    mu_ovr = np.full(energies.size, 0.4, dtype=np.float64)
    ref_map = evaluate_transmission_map_gpu(energies, thicknesses, mu_per_mm_override=mu_ovr, device="cpu")

    with patch("muslice.gpu_backend.get_gpu_backend", return_value=fake_cu):
        for exc_type in (RuntimeError, TypeError):
            with patch(
                "muslice.gpu_backend._get_cupy_map_kernel",
                side_effect=exc_type("boom cupy map"),
            ):
                with pytest.raises(exc_type, match="boom cupy map"):
                    evaluate_transmission_map_gpu(
                        energies, thicknesses, mu_per_mm_override=mu_ovr, device="cupy"
                    )
                with pytest.warns(RuntimeWarning, match="boom cupy map"):
                    fb = evaluate_transmission_map_gpu(
                        energies, thicknesses, mu_per_mm_override=mu_ovr, device="auto"
                    )
                assert fb["backend"] == "cpu"
                np.testing.assert_allclose(fb["transmission_total"], ref_map["transmission_total"], rtol=1e-13)

        comps = [{"Ti": 0.64, "Nb": 0.24, "Zr": 0.04, "Sn": 0.08}] * 32
        rhos = [5.5] * 32
        ref_sw = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, device="cpu")
        for exc_type in (RuntimeError, TypeError):
            fake_cp_sw = SimpleNamespace(asarray=lambda *a, **k: (_ for _ in ()).throw(exc_type("boom cupy sweep")))
            with patch.dict("sys.modules", {"cupy": fake_cp_sw}):
                with pytest.raises(exc_type, match="boom cupy sweep"):
                    evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, device="cupy")
                with pytest.warns(RuntimeWarning, match="boom cupy sweep"):
                    fb_sw = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, device="auto")
                assert fb_sw["backend"] == "cpu"
                np.testing.assert_allclose(
                    fb_sw["optimal_thickness_mm"], ref_sw["optimal_thickness_mm"], rtol=1e-13
                )

    with patch("muslice.gpu_backend.get_gpu_backend", return_value=fake_cl):
        for exc_type in (RuntimeError, TypeError):
            with patch(
                "muslice.gpu_backend._get_opencl_muslice_kernel",
                side_effect=exc_type("boom opencl map"),
            ):
                with pytest.raises(exc_type, match="boom opencl map"):
                    evaluate_transmission_map_gpu(
                        energies, thicknesses, mu_per_mm_override=mu_ovr, device="opencl"
                    )
                with pytest.warns(RuntimeWarning, match="boom opencl map"):
                    fb_cl = evaluate_transmission_map_gpu(
                        energies, thicknesses, mu_per_mm_override=mu_ovr, device="auto"
                    )
                assert fb_cl["backend"] == "cpu"
                np.testing.assert_allclose(
                    fb_cl["transmission_total"], ref_map["transmission_total"], rtol=1e-13
                )

        # Honest backend reporting for composition sweep when opencl is requested (no OpenCL sweep kernel)
        with pytest.warns(RuntimeWarning, match="OpenCL kernel not implemented"):
            sw_cl = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, device="opencl")
        assert sw_cl["backend"] == "cpu"
        np.testing.assert_allclose(sw_cl["optimal_thickness_mm"], ref_sw["optimal_thickness_mm"], rtol=1e-13)


def test_oom_chunk_halving_and_fallback_at_chunk_one() -> None:
    energies = np.linspace(30.0, 110.0, 8)
    thicknesses = np.linspace(0.1, 3.0, 16)
    mu_ovr = np.linspace(1.2, 0.3, 8)
    ref_map = evaluate_transmission_map_gpu(energies, thicknesses, mu_per_mm_override=mu_ovr, device="cpu")

    if get_gpu_backend("cupy").backend == "cupy":
        import cupy as cp
        from muslice import gpu_backend as gb

        orig_kern = gb._get_cupy_map_kernel()
        seen_chunks: list[int] = []

        def flaky_cu_kern(g_mue, g_emo, g_t, tilt, ts, tt, fm):
            seen_chunks.append(int(g_mue.shape[0]))
            if g_mue.shape[0] > 2:
                raise cp.cuda.memory.OutOfMemoryError(0, 1)
            return orig_kern(g_mue, g_emo, g_t, tilt, ts, tt, fm)

        with patch("muslice.gpu_backend.estimate_vram_batch_size", return_value=8):
            with patch("muslice.gpu_backend._get_cupy_map_kernel", return_value=flaky_cu_kern):
                res_cu = evaluate_transmission_map_gpu(
                    energies, thicknesses, mu_per_mm_override=mu_ovr, device="cupy"
                )
        assert seen_chunks[0] == 8 and 4 in seen_chunks and 2 in seen_chunks
        assert res_cu["backend"] == "cupy"
        np.testing.assert_allclose(res_cu["transmission_total"], ref_map["transmission_total"], rtol=1e-13)

        def always_oom_cu(*_args, **_kwargs):
            raise cp.cuda.memory.OutOfMemoryError(0, 1)

        with patch("muslice.gpu_backend.estimate_vram_batch_size", return_value=2):
            with patch("muslice.gpu_backend._get_cupy_map_kernel", return_value=always_oom_cu):
                with pytest.warns(RuntimeWarning, match="OOM at chunk=1"):
                    res_fb = evaluate_transmission_map_gpu(
                        energies[:4], thicknesses, mu_per_mm_override=mu_ovr[:4], device="cupy"
                    )
        assert res_fb["backend"] == "cpu"
        np.testing.assert_allclose(res_fb["transmission_total"], ref_map["transmission_total"][:4], rtol=1e-13)

        # Composition thickness sweep CuPy OOM chunk-halving + chunk=1 fallback
        comps = [{"Ti": 0.64, "Nb": 0.24, "Zr": 0.04, "Sn": 0.08}] * 8
        rhos = [5.5] * 8
        ref_sw = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, device="cpu")
        seen_sw_chunks: list[int] = []
        orig_asarray = cp.asarray

        def flaky_sw_asarray(arr, *args, **kwargs):
            out = orig_asarray(arr, *args, **kwargs)
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 4:
                seen_sw_chunks.append(int(arr.shape[0]))
                if arr.shape[0] > 2:
                    raise cp.cuda.memory.OutOfMemoryError(0, 1)
            return out

        with patch("muslice.gpu_backend.estimate_vram_batch_size", return_value=8):
            with patch.object(cp, "asarray", side_effect=flaky_sw_asarray):
                res_sw = evaluate_composition_thickness_sweep_gpu(comps, rhos, energies, device="cupy")
        assert seen_sw_chunks[0] == 8 and 4 in seen_sw_chunks and 2 in seen_sw_chunks
        assert res_sw["backend"] == "cupy"
        np.testing.assert_allclose(res_sw["optimal_thickness_mm"], ref_sw["optimal_thickness_mm"], rtol=1e-13)

        def always_oom_sw_asarray(arr, *args, **kwargs):
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 4:
                raise cp.cuda.memory.OutOfMemoryError(0, 1)
            return orig_asarray(arr, *args, **kwargs)

        with patch("muslice.gpu_backend.estimate_vram_batch_size", return_value=2):
            with patch.object(cp, "asarray", side_effect=always_oom_sw_asarray):
                with pytest.warns(RuntimeWarning, match="OOM at chunk=1"):
                    res_sw_fb = evaluate_composition_thickness_sweep_gpu(
                        comps[:4], rhos[:4], energies, device="cupy"
                    )
        assert res_sw_fb["backend"] == "cpu"
        np.testing.assert_allclose(
            res_sw_fb["optimal_thickness_mm"], ref_sw["optimal_thickness_mm"][:4], rtol=1e-13
        )

    if get_gpu_backend("opencl").backend == "opencl":
        import pyopencl as cl
        from muslice import gpu_backend as gb

        info_cl = get_gpu_backend("opencl")
        assert info_cl.platform_index is not None and info_cl.device_index is not None
        ctx, queue, orig_kern, dev_lock = gb._get_opencl_muslice_kernel(info_cl.platform_index, info_cl.device_index)
        seen_cl_chunks: list[int] = []

        def flaky_cl_kern(q, gsize, lsize, d_mue, d_emo, d_t, tilt, m_val, nt_val, d_ts, d_tt, d_fm):
            m_int = int(m_val)
            seen_cl_chunks.append(m_int)
            if m_int > 2:
                raise cl.MemoryError("mem_object_allocation_failure")
            return orig_kern(q, gsize, lsize, d_mue, d_emo, d_t, tilt, m_val, nt_val, d_ts, d_tt, d_fm)

        with patch("muslice.gpu_backend.estimate_vram_batch_size", return_value=8):
            with patch(
                "muslice.gpu_backend._get_opencl_muslice_kernel",
                return_value=(ctx, queue, flaky_cl_kern, dev_lock),
            ):
                res_cl = evaluate_transmission_map_gpu(
                    energies, thicknesses, mu_per_mm_override=mu_ovr, device="opencl"
                )
        assert seen_cl_chunks[0] == 8 and 4 in seen_cl_chunks and 2 in seen_cl_chunks
        assert res_cl["backend"] == "opencl"
        np.testing.assert_allclose(res_cl["transmission_total"], ref_map["transmission_total"], rtol=1e-13)

        def always_oom_cl(*_args, **_kwargs):
            raise cl.MemoryError("out_of_resources")

        with patch("muslice.gpu_backend.estimate_vram_batch_size", return_value=2):
            with patch(
                "muslice.gpu_backend._get_opencl_muslice_kernel",
                return_value=(ctx, queue, always_oom_cl, dev_lock),
            ):
                with pytest.warns(RuntimeWarning, match="OOM at chunk=1"):
                    res_cl_fb = evaluate_transmission_map_gpu(
                        energies[:4], thicknesses, mu_per_mm_override=mu_ovr[:4], device="opencl"
                    )
        assert res_cl_fb["backend"] == "cpu"
        np.testing.assert_allclose(
            res_cl_fb["transmission_total"], ref_map["transmission_total"][:4], rtol=1e-13
        )


def test_zero_gpu_dlls_loaded_in_cpu_and_synrad_gpu_zero_modes() -> None:
    repo_root = os.path.dirname(os.path.dirname(__file__))
    probe_code = """
import ctypes
import json
import sys
import numpy as np
from muslice import (
    device_context,
    evaluate_composition_thickness_sweep_gpu,
    evaluate_transmission_map_gpu,
    get_gpu_backend,
)
from muslice.app import main, transmission_map_2d

def loaded_gpu_dlls():
    dlls = []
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
        ok = psapi.EnumProcessModulesEx(proc, mods, ctypes.sizeof(mods), ctypes.byref(needed), 0x03)
        assert ok, "EnumProcessModulesEx failed"
        count = min(2048, needed.value // ctypes.sizeof(wintypes.HMODULE))
        assert count > 5, f"Unexpectedly few loaded modules: {count}"
        buf = ctypes.create_unicode_buffer(512)
        for idx in range(count):
            if psapi.GetModuleFileNameExW(proc, mods[idx], buf, 512):
                name = buf.value.lower()
                if any(tok in name for tok in ("nvcuda", "cudart", "nvrtc", "cublas", "curand", "cusolver", "cufft", "opencl")):
                    dlls.append(buf.value)
    return dlls

with device_context("cpu"):
    info = get_gpu_backend()
    energies = np.linspace(30.0, 100.0, 64)
    thicknesses = np.linspace(0.1, 2.0, 64)
    res_map = evaluate_transmission_map_gpu(energies, thicknesses, mu_per_mm_override=np.full(64, 0.5), device="cpu")
    res_e2e = transmission_map_2d(energies, thicknesses, {"Ti": 0.64, "Nb": 0.24, "Zr": 0.04, "Sn": 0.08}, 5.5, device="cpu")
    res_sw = evaluate_composition_thickness_sweep_gpu([{"Ti": 1.0}] * 32, [4.5] * 32, energies, device="cpu")
    assert main(["--no-gpu", "--check-backend"]) == 0

out = {
    "backend": info.backend,
    "map_backend": res_map["backend"],
    "e2e_backend": res_e2e["backend"],
    "sw_backend": res_sw["backend"],
    "cupy_imported": "cupy" in sys.modules,
    "pyopencl_imported": "pyopencl" in sys.modules,
    "gpu_dlls": loaded_gpu_dlls(),
}
print(json.dumps(out))
"""
    for extra_env in ({}, {"SYNRAD_GPU": "0"}):
        env = os.environ.copy()
        env.pop("MUSLICE_DEVICE", None)
        env.pop("SYNRAD_GPU", None)
        env["PYTHONPATH"] = os.path.join(repo_root, "src")
        env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["backend"] == "cpu"
        assert payload["map_backend"] == "cpu"
        assert payload["e2e_backend"] == "cpu"
        assert payload["sw_backend"] == "cpu"
        assert payload["cupy_imported"] is False
        assert payload["pyopencl_imported"] is False
        assert payload["gpu_dlls"] == []
