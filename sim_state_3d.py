import chex
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class SimState3D:
    """Immutable state for the 3D hydrostatic sigma-coordinate model.

    Grid: Arakawa-C horizontal staggering, layer-centered vertical.
    Sigma layers are uniform: dsigma = 1/nz, sigma_k = -(k+0.5)/nz for k=0..nz-1.
    """
    eta: chex.Array     # free surface elevation, shape (ny, nx)
    u: chex.Array       # x-velocity at x-faces per layer, shape (nz, ny, nx+1)
    v: chex.Array       # y-velocity at y-faces per layer, shape (nz, ny+1, nx)
    omega: chex.Array   # sigma vertical velocity at layer interfaces, shape (nz+1, ny, nx)
    h: chex.Array       # bathymetry (still water depth, positive down), shape (ny, nx)
    is_wet: chex.Array  # wet/dry mask, shape (ny, nx)

    @classmethod
    def create(cls, nx: int, ny: int, nz: int, h_depth: float = 10.0):
        return cls(
            eta=jnp.zeros((ny, nx)),
            u=jnp.zeros((nz, ny, nx + 1)),
            v=jnp.zeros((nz, ny + 1, nx)),
            omega=jnp.zeros((nz + 1, ny, nx)),
            h=jnp.ones((ny, nx)) * h_depth,
            is_wet=jnp.ones((ny, nx)),
        )
