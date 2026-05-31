import chex
import jax.numpy as jnp
from flax import struct

@struct.dataclass
class SimState:
    """Immutable state container for the simulation."""
    zeta: chex.Array   # Water surface elevation, shape (nx,) or (ny, nx)
    u: chex.Array      # u velocity at interfaces, shape (nx+1,) or (ny, nx+1)
    v: chex.Array      # v velocity at interfaces, (ny+1, nx) or zeros in 1D
    h: chex.Array      # Bathymetry at centers, shape (nx,) or (ny, nx)
    is_wet: chex.Array # Wet/Dry mask, shape (nx,) or (ny, nx)
    w_s: chex.Array    # Vertical velocity at Surface, shape (nx,) or (ny, nx)
    w_b: chex.Array    # Vertical velocity at Bottom, shape (nx,) or (ny, nx)
    q: chex.Array      # Non-hydrostatic pressure (for NH solver), shape (nx,) or (ny, nx)
    c: chex.Array      # Passive tracer concentration at centers, shape (nx,) or (ny, nx)

    @classmethod
    def create(cls, nx: int, ny: int = 1, h_depth: float = 10.0):
        # Determine shapes based on dimension
        if ny > 1:
            # 2D Shapes
            zeta_shape = (ny, nx)
            u_shape = (ny, nx + 1)
            v_shape = (ny + 1, nx)
        else:
            # 1D Shapes
            zeta_shape = (nx,)
            u_shape = (nx + 1,)
            v_shape = (1,) # Dummy
        
        return cls(
            zeta = jnp.zeros(zeta_shape),
            u = jnp.zeros(u_shape),
            v = jnp.zeros(v_shape),  # Will not be used for the 1D version of the code
            h = jnp.ones(zeta_shape) * h_depth,  # Constant reference water depth initialization 
            is_wet = jnp.ones(zeta_shape), 
            w_s = jnp.zeros(zeta_shape),
            w_b = jnp.zeros(zeta_shape),
            q = jnp.zeros(zeta_shape),
            c = jnp.zeros(zeta_shape)
        )