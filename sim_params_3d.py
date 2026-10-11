from flax import struct


@struct.dataclass
class SimParams3D:
    """Simulation parameters for 3D hydrostatic primitive equations in sigma coordinates."""
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dt: float
    g: float = 9.81
    min_depth: float = 1e-3
    nu_v: float = 0.01  # vertical eddy viscosity (m^2/s)
    nu_h: float = 0.0   # horizontal diffusion (m^2/s), 0 = off
    open_x_boundary: bool = False
    sponge_cells: int = 0
    sponge_rate: float = 0.0
