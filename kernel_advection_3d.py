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
        """Centered momentum advection in advective form: -omega*q_sigma."""
        # Sigma decreases as the layer index increases.
        sigma_step = -1.0 / params.nz
        # Enforce impermeable sigma interfaces before averaging to layer centers.
        interfaces = state.omega.at[0].set(0.0).at[-1].set(0.0)
        omega = 0.5 * (interfaces[:-1] + interfaces[1:])

        omega_pad_x = jnp.pad(omega, ((0, 0), (0, 0), (1, 1)), mode="edge")
        omega_at_u = (omega_pad_x[:, :, :-1] + omega_pad_x[:, :, 1:]) * 0.5
        omega_pad_y = jnp.pad(omega, ((0, 0), (1, 1), (0, 0)), mode="edge")
        omega_at_v = (omega_pad_y[:, :-1, :] + omega_pad_y[:, 1:, :]) * 0.5

        return (
            -omega_at_u * _centered_derivative(state.u, sigma_step, axis=0),
            -omega_at_v * _centered_derivative(state.v, sigma_step, axis=0),
        )
