"""MuSlice — SXRD/SAXS transmission thickness designer."""

__version__ = "1.0.0"
__app_name__ = "MuSlice"
__tagline__ = "Design the sample thickness that lets the beam through"

from muslice.gpu_backend import (
    GPUBackendInfo,
    device_context,
    evaluate_composition_thickness_sweep_gpu,
    evaluate_transmission_map_gpu,
    get_gpu_backend,
)

__all__ = [
    "__version__",
    "__app_name__",
    "__tagline__",
    "GPUBackendInfo",
    "device_context",
    "get_gpu_backend",
    "evaluate_transmission_map_gpu",
    "evaluate_composition_thickness_sweep_gpu",
]
