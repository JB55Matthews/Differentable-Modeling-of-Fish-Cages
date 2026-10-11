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
        open_x_boundary=BreakwaterConfig.OPEN_X_BOUNDARY,
        sponge_cells=BreakwaterConfig.SPONGE_CELLS,
        sponge_rate=BreakwaterConfig.SPONGE_RATE,
    )


@jax.jit
def build_bathymetry():
    """Mild planar seabed slope from 12 m to 9 m water depth."""
    x = (jnp.arange(BreakwaterConfig.NX) + 0.5) * BreakwaterConfig.DX
    domain_x = BreakwaterConfig.NX * BreakwaterConfig.DX
    h_profile = BreakwaterConfig.H0 + (
        BreakwaterConfig.H_SHALLOW - BreakwaterConfig.H0
    ) * x / domain_x
    return jnp.broadcast_to(
        h_profile[None, :],
        (BreakwaterConfig.NY, BreakwaterConfig.NX),
    ).copy()


def create_initial_state(params):
    h_static = build_bathymetry()
    return SimState3D.create(nx=BreakwaterConfig.NX, ny=BreakwaterConfig.NY, nz=BreakwaterConfig.NZ).replace(h=h_static)


@partial(jax.jit, static_argnums=(1,))
def init_soliton_3d(state, params, amplitude=BreakwaterConfig.WAVE_AMPLITUDE, x0=BreakwaterConfig.WAVE_X0):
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
