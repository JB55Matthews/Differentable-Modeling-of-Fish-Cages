from kernel_advection_3d import AdvectionKernels3D
from kernel_boundary_3d import BoundaryKernels3D
from kernel_continuity_3d import ContinuityKernels3D
from kernel_diffusion_3d import DiffusionKernels3D
from kernel_pressure_3d import PressureKernels3D


class Kernels3D(
    ContinuityKernels3D,
    AdvectionKernels3D,
    DiffusionKernels3D,
    PressureKernels3D,
    BoundaryKernels3D,
):
    """Compatibility facade for the core 3D hydrodynamic kernels.

    Keep this facade stable. New fish-farm or mooring physics should compose
    around Solver3D rather than modifying these equation kernels.
    """
