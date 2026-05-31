import jax.numpy as jnp

from sim_params import SimParams
from sim_state import SimState

def get_5point_stencil_features(state: SimState, params: SimParams) -> jnp.ndarray:
    """Legacy: Returns shape [nx, 7]."""
    z_scale = params.depth_ref * 0.2
    z = state.zeta / z_scale
    u_c = (state.u[:-1] + state.u[1:]) / 4.0
    h_scale = params.depth_ref / 2.0
    h = (state.h - params.depth_ref) / h_scale
    z_p = jnp.pad(z, (2,2), mode='edge')
    return jnp.stack([u_c, z, z_p[1:-3], z_p[3:-1], z_p[:-4], z_p[4:], h], axis=-1)