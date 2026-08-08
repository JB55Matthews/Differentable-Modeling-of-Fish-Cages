from functools import partial

import jax
import jax.numpy as jnp

from breakwater_config import BreakwaterConfig 
from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


def create_params():
    return SimParams3D(
        nx=BreakwaterConfig.NX,
        ny=BreakwaterConfig.NY,
        nz=BreakwaterConfig.NZ,
        dx=BreakwaterConfig.DX,
        dy=BreakwaterConfig.DY,
        dt=BreakwaterConfig.DT,
        g=BreakwaterConfig.G,
        nu_v=0.001,
        nu_h=0.1,
    )


@jax.jit
def build_bathymetry():
    """Linear slope across the entire submerged domain."""
    x_grid = jnp.arange(BreakwaterConfig.NX) * BreakwaterConfig.DX
    min_depth = 0.5
    h_profile = BreakwaterConfig.H0 - (BreakwaterConfig.H0 - min_depth) * x_grid / ((BreakwaterConfig.NX - 1) * BreakwaterConfig.DX)
    return jnp.broadcast_to(h_profile, (BreakwaterConfig.NY, BreakwaterConfig.NX)).copy()


def create_initial_state(params):
    h_static = build_bathymetry()
    return SimState3D.create(nx=BreakwaterConfig.NX, ny=BreakwaterConfig.NY, nz=BreakwaterConfig.NZ).replace(h=h_static)


@partial(jax.jit, static_argnums=(1,))
def init_soliton_3d(state, params, amplitude=1.0, x0=20.0):
    """Soliton wave with depth-uniform velocity profile."""
    x_c = (jnp.arange(BreakwaterConfig.NX) + 0.5) * BreakwaterConfig.DX
    X_c, _ = jnp.meshgrid(x_c, jnp.arange(BreakwaterConfig.NY) * BreakwaterConfig.DY)
    k = jnp.sqrt(3.0 * amplitude / (4.0 * BreakwaterConfig.H0**3))
    c = jnp.sqrt(BreakwaterConfig.G * (BreakwaterConfig.H0 + amplitude))
    eta = amplitude * (1.0 / jnp.cosh(k * (X_c - x0)))**2

    x_u = jnp.arange(BreakwaterConfig.NX + 1) * BreakwaterConfig.DX
    X_u, _ = jnp.meshgrid(x_u, jnp.arange(BreakwaterConfig.NY) * BreakwaterConfig.DY)
    eta_u = amplitude * (1.0 / jnp.cosh(k * (X_u - x0)))**2
    u_val = c * eta_u / (BreakwaterConfig.H0 + eta_u)

    u_3d = jnp.broadcast_to(u_val[None, :, :], (params.nz, BreakwaterConfig.NY, BreakwaterConfig.NX + 1)).copy()
    return state.replace(eta=eta, u=u_3d)
