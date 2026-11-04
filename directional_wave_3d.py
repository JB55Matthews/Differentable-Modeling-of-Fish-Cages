"""Directional incident-wave inputs shared by optimization experiments.

These helpers only construct and inject incident conditions. They do not alter
the hydrodynamic solver or its governing equations.
"""

import chex
import jax.numpy as jnp

from breakwater_config import BreakwaterConfig
from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


def initialize_directional_wave(
    state: SimState3D,
    params: SimParams3D,
    amplitude: chex.Array | float,
    x0: float,
    heading_degrees: float,
) -> SimState3D:
    """Return a full-width solitary-wave-shaped pulse at one heading."""
    angle = jnp.deg2rad(heading_degrees)
    cos_angle = jnp.cos(angle)
    sin_angle = jnp.sin(angle)
    centre_y = 0.5 * params.ny * params.dy
    reference_depth = BreakwaterConfig.H0
    wave_number = jnp.sqrt(3.0 * amplitude / (4.0 * reference_depth**3))
    phase_speed = jnp.sqrt(params.g * (reference_depth + amplitude))

    x_cell = (jnp.arange(params.nx) + 0.5) * params.dx
    y_cell = (jnp.arange(params.ny) + 0.5) * params.dy
    x_grid, y_grid = jnp.meshgrid(x_cell, y_cell)
    coordinate = (
        (x_grid - x0) * cos_angle
        + (y_grid - centre_y) * sin_angle
    )
    eta = amplitude / jnp.cosh(wave_number * coordinate) ** 2

    x_face = jnp.arange(params.nx + 1) * params.dx
    x_u, y_u = jnp.meshgrid(x_face, y_cell)
    coordinate_u = (
        (x_u - x0) * cos_angle
        + (y_u - centre_y) * sin_angle
    )
    eta_u = amplitude / jnp.cosh(wave_number * coordinate_u) ** 2
    speed_u = phase_speed * eta_u / (reference_depth + eta_u)
    u = jnp.broadcast_to(
        (speed_u * cos_angle)[None, :, :],
        (params.nz, params.ny, params.nx + 1),
    ).copy()

    y_face = jnp.arange(params.ny + 1) * params.dy
    x_v, y_v = jnp.meshgrid(x_cell, y_face)
    coordinate_v = (
        (x_v - x0) * cos_angle
        + (y_v - centre_y) * sin_angle
    )
    eta_v = amplitude / jnp.cosh(wave_number * coordinate_v) ** 2
    speed_v = phase_speed * eta_v / (reference_depth + eta_v)
    v = jnp.broadcast_to(
        (speed_v * sin_angle)[None, :, :],
        (params.nz, params.ny + 1, params.nx),
    ).copy()
    return state.replace(eta=eta, u=u, v=v)


def superimpose_wave(state: SimState3D, wave: SimState3D) -> SimState3D:
    """Add one incident pulse to a continuous water state."""
    return state.replace(
        eta=state.eta + wave.eta,
        u=state.u + wave.u,
        v=state.v + wave.v,
    )
