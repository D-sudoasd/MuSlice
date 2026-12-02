# -*- coding: utf-8 -*-
"""GPU acceleration unit & numerical equivalence tests for MuSlice."""

from __future__ import annotations

import json
from types import SimpleNamespace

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
