import chex
import jax.numpy as jnp
from flax import struct

@struct.dataclass
class SimState:
    """Immutable state container for the simulation."""
    zeta: chex.Array   # Water surface elevation, shape (ny, nx)
    u: chex.Array      # x velocity at interfaces, shape (ny, nx+1)
    v: chex.Array      # y velocity at interfaces, shape (ny+1, nx)
    h: chex.Array      # Bathymetry at centers, shape (ny, nx)
    is_wet: chex.Array # Wet/dry mask, shape (ny, nx)

    @classmethod
    def create(cls, nx: int, ny: int, h_depth: float = 10.0):
        zeta_shape = (ny, nx)
        return cls(
            zeta = jnp.zeros(zeta_shape),
            u = jnp.zeros((ny, nx + 1)),
            v = jnp.zeros((ny + 1, nx)),
            h = jnp.ones(zeta_shape) * h_depth,
            is_wet = jnp.ones(zeta_shape),
        )
