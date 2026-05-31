from flax import struct

@struct.dataclass
class SimParams:
    """Simulation constants for the breakwater optimization."""
    dx: float
    dy: float
    dt: float
    g: float = 9.81
    min_depth: float = 1e-3
