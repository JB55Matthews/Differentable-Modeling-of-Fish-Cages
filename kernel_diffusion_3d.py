import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class DiffusionKernels3D:
    """Vertical and optional horizontal diffusion kernels."""

    def vertical_diffusion(self, state: SimState3D, params: SimParams3D):
        """Vertical viscosity in sigma coordinates: (nu_v / D^2) * q_sigma_sigma."""
        D = jnp.maximum(state.h + state.eta, 0.0)
        dsigma = 1.0 / params.nz

        D_pad_x = jnp.pad(D, ((0, 0), (1, 1)), mode="edge")
        D_at_u = (D_pad_x[:, :-1] + D_pad_x[:, 1:]) * 0.5

        D_pad_y = jnp.pad(D, ((1, 1), (0, 0)), mode="edge")
        D_at_v = (D_pad_y[:-1, :] + D_pad_y[1:, :]) * 0.5

        u = state.u
        u_pad = jnp.pad(u, ((1, 1), (0, 0), (0, 0)), mode="edge")
        d2u = (u_pad[2:] - 2 * u + u_pad[:-2]) / (dsigma**2)
        visc_u = params.nu_v * d2u / jnp.maximum(D_at_u, params.min_depth)[None, :, :] ** 2

        v = state.v
        v_pad = jnp.pad(v, ((1, 1), (0, 0), (0, 0)), mode="edge")
        d2v = (v_pad[2:] - 2 * v + v_pad[:-2]) / (dsigma**2)
        visc_v = params.nu_v * d2v / jnp.maximum(D_at_v, params.min_depth)[None, :, :] ** 2

        return visc_u, visc_v

    def horizontal_diffusion(self, state: SimState3D, params: SimParams3D):
        """Defined for future use; Solver3D.step does not currently call this."""
        nu_h = params.nu_h
        if nu_h == 0.0:
            zeros_u = jnp.zeros_like(state.u)
            zeros_v = jnp.zeros_like(state.v)
            return zeros_u, zeros_v

        u = state.u
        v = state.v

        u_px = jnp.pad(u, ((0, 0), (0, 0), (1, 1)), mode="edge")
        d2u_dx2 = (u_px[:, :, 2:] - 2 * u + u_px[:, :, :-2]) / (params.dx**2)
        u_py = jnp.pad(u, ((0, 0), (1, 1), (0, 0)), mode="edge")
        d2u_dy2 = (u_py[:, 2:, :] - 2 * u + u_py[:, :-2, :]) / (params.dy**2)
        diff_u = nu_h * (d2u_dx2 + d2u_dy2)

        v_px = jnp.pad(v, ((0, 0), (0, 0), (1, 1)), mode="edge")
        d2v_dx2 = (v_px[:, :, 2:] - 2 * v + v_px[:, :, :-2]) / (params.dx**2)
        v_py = jnp.pad(v, ((0, 0), (1, 1), (0, 0)), mode="edge")
        d2v_dy2 = (v_py[:, 2:, :] - 2 * v + v_py[:, :-2, :]) / (params.dy**2)
        diff_v = nu_h * (d2v_dx2 + d2v_dy2)

        return diff_u, diff_v
