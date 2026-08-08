import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class PressureKernels3D:
    """Hydrostatic barotropic pressure-gradient kernels."""

    def pressure_gradient(self, state: SimState3D, params: SimParams3D):
        """Hydrostatic pressure acceleration: -g*eta_x and -g*eta_y."""
        eta = state.eta

        eta_pad_x = jnp.pad(eta, ((0, 0), (1, 1)), mode="edge")
        deta_dx = (eta_pad_x[:, 1:] - eta_pad_x[:, :-1]) / params.dx

        eta_pad_y = jnp.pad(eta, ((1, 1), (0, 0)), mode="edge")
        deta_dy = (eta_pad_y[1:, :] - eta_pad_y[:-1, :]) / params.dy

        pg_u = -params.g * deta_dx[None, :, :]
        pg_v = -params.g * deta_dy[None, :, :]

        return pg_u, pg_v
