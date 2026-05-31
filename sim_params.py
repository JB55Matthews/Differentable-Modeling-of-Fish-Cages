from flax import struct
import chex

@struct.dataclass
class SimParams:
    """Required simulation parameters and immutable physics constants"""
    dx: float
    dt: float
    nx: int

    # 2D extensions (optional/defaults for 1D)
    ny: int = 1
    dy: float = 0.0

    g: float = 9.81
    rho: float = 1000.0
    min_depth: float = 1e-3
    n_roughness: float = 0.0

    # Reference depth for feature normalization
    depth_ref: float = 10.0

    boundary_type: int = 0      # 0 = Open, 1 = Wall
    use_mca: int = 1            # 1 = True (More accurate advection), 0 = False
    use_nh: int = 1             # 1 = True (Non-Hydrostatic enabled), 0 = False
    use_central_flux: int = 0   # 1 = True (For standing wave benchmark), 0 = False (Standard upwind)

    # Solver tolerance for 2D Poisson solver
    tol: float = 1e-5
    max_iter: int = 100

    # Precompute the bottom topography slopes
    dh_dx: chex.Array = None
    dh_dy: chex.Array = None

    @property
    def is_2d(self):
        return self.ny > 1