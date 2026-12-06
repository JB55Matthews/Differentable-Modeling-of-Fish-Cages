import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


def _centered_derivative(q, spacing, axis):
    q = jnp.moveaxis(q, axis, -1)
    if q.shape[-1] == 1:
        return jnp.zeros_like(jnp.moveaxis(q, -1, axis))
    if q.shape[-1] == 2:
        slope = (q[..., 1:] - q[..., :1]) / spacing
        return jnp.moveaxis(jnp.broadcast_to(slope, q.shape), -1, axis)

    # Use one-sided second-order stencils at the outermost stored points.
    left = -3 * q[..., :1] + 4 * q[..., 1:2] - q[..., 2:3]
    middle = q[..., 2:] - q[..., :-2]
    right = 3 * q[..., -1:] - 4 * q[..., -2:-1] + q[..., -3:-2]
    derivative = jnp.concatenate((left, middle, right), axis=-1) / (2 * spacing)
    return jnp.moveaxis(derivative, -1, axis)


class AdvectionKernels3D:
    """Horizontal and sigma-vertical velocity advection kernels."""

    def horizontal_advection_u(self, state: SimState3D, params: SimParams3D):
        """u-momentum horizontal advection: -u*u_x - v*u_y."""
        u = state.u
        v = state.v

        # Interpolate in both directions to the target u-face.
        v_center = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
        v_pad = jnp.pad(v_center, ((0, 0), (0, 0), (1, 1)), mode="edge")
        v_at_u = 0.5 * (v_pad[:, :, :-1] + v_pad[:, :, 1:])
        return -(
            u * _centered_derivative(u, params.dx, axis=2)
            + v_at_u * _centered_derivative(u, params.dy, axis=1)
        )

    def horizontal_advection_v(self, state: SimState3D, params: SimParams3D):
        """v-momentum horizontal advection: -u*v_x - v*v_y."""
        v = state.v
        u = state.u

        u_center = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
        u_pad = jnp.pad(u_center, ((0, 0), (1, 1), (0, 0)), mode="edge")
        u_at_v = 0.5 * (u_pad[:, :-1, :] + u_pad[:, 1:, :])
        return -(
            u_at_v * _centered_derivative(v, params.dx, axis=2)
            + v * _centered_derivative(v, params.dy, axis=1)
        )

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
