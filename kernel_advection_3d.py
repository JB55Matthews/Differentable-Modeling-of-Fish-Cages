import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class AdvectionKernels3D:
    """Horizontal and sigma-vertical velocity advection kernels."""

    def horizontal_advection_u(self, state: SimState3D, params: SimParams3D):
        """u-momentum horizontal advection: -u*u_x - v*u_y."""
        u = state.u
        v = state.v

        u_pad = jnp.pad(u, ((0, 0), (0, 0), (1, 1)), mode="edge")
        du_L = u - u_pad[:, :, :-2]
        du_R = u_pad[:, :, 2:] - u
        adv_u_x = jnp.where(u > 0, du_L, du_R) * u / params.dx

        v_pad = jnp.pad(v, ((0, 0), (0, 0), (0, 1)), mode="edge")
        v_at_u_face = (v_pad[:, :-1, :] + v_pad[:, 1:, :]) * 0.5

        u_pad_y = jnp.pad(u, ((0, 0), (1, 1), (0, 0)), mode="edge")
        du_D = u - u_pad_y[:, :-2, :]
        du_U = u_pad_y[:, 2:, :] - u
        adv_u_y = jnp.where(v_at_u_face > 0, du_D, du_U) * v_at_u_face / params.dy

        return -(adv_u_x + adv_u_y)

    def horizontal_advection_v(self, state: SimState3D, params: SimParams3D):
        """v-momentum horizontal advection: -u*v_x - v*v_y."""
        v = state.v
        u = state.u

        v_pad = jnp.pad(v, ((0, 0), (1, 1), (0, 0)), mode="edge")
        dv_D = v - v_pad[:, :-2, :]
        dv_U = v_pad[:, 2:, :] - v
        adv_v_y = jnp.where(v > 0, dv_D, dv_U) * v / params.dy

        u_pad = jnp.pad(u, ((0, 0), (1, 0), (0, 0)), mode="edge")
        u_at_v_face = (u_pad[:, :, :-1] + u_pad[:, :, 1:]) * 0.5

        v_pad_x = jnp.pad(v, ((0, 0), (0, 0), (1, 1)), mode="edge")
        dv_L = v - v_pad_x[:, :, :-2]
        dv_R = v_pad_x[:, :, 2:] - v
        adv_v_x = jnp.where(u_at_v_face > 0, dv_L, dv_R) * u_at_v_face / params.dx

        return -(adv_v_x + adv_v_y)

    def vertical_advection(self, state: SimState3D, params: SimParams3D):
        """Momentum vertical advection in sigma coordinates: -omega*q_sigma."""
        dsigma = 1.0 / params.nz

        omega = state.omega
        u = state.u
        v = state.v

        omega_pad_x = jnp.pad(omega, ((0, 0), (0, 0), (1, 1)), mode="edge")
        omega_at_u = (omega_pad_x[:, :, :-1] + omega_pad_x[:, :, 1:]) * 0.5

        omega_int_u = omega_at_u[1:-1]
        u_above = u[:-1]
        u_below = u[1:]

        flux_u = jnp.where(omega_int_u < 0, u_above, u_below) * omega_int_u
        flux_u_full = jnp.pad(flux_u, ((1, 1), (0, 0), (0, 0)))
        vadv_u = (flux_u_full[:-1] - flux_u_full[1:]) / dsigma

        omega_pad_y = jnp.pad(omega, ((0, 0), (1, 1), (0, 0)), mode="edge")
        omega_at_v = (omega_pad_y[:, :-1, :] + omega_pad_y[:, 1:, :]) * 0.5

        omega_int_v = omega_at_v[1:-1]
        v_above = v[:-1]
        v_below = v[1:]

        flux_v = jnp.where(omega_int_v < 0, v_above, v_below) * omega_int_v
        flux_v_full = jnp.pad(flux_v, ((1, 1), (0, 0), (0, 0)))
        vadv_v = (flux_v_full[:-1] - flux_v_full[1:]) / dsigma

        return vadv_u, vadv_v
