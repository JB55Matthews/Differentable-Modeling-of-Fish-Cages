import jax
import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class ContinuityKernels3D:
    """Free-surface and diagnostic omega kernels for the 3D solver."""

    def compute_depth(self, state: SimState3D):
        return jnp.maximum(state.h + state.eta, 0.0)

    def depth_averaged_velocity(self, state: SimState3D, params: SimParams3D):
        dsigma = 1.0 / params.nz
        u_bar = jnp.sum(state.u, axis=0) * dsigma
        v_bar = jnp.sum(state.v, axis=0) * dsigma
        return u_bar, v_bar

    def update_free_surface(self, state: SimState3D, params: SimParams3D) -> SimState3D:
        """d(eta)/dt + d(D*u_bar)/dx + d(D*v_bar)/dy = 0."""
        D = self.compute_depth(state)
        eta = state.eta
        u_bar, v_bar = self.depth_averaged_velocity(state, params)

        u_p = (u_bar + jnp.abs(u_bar)) * 0.5
        u_n = (u_bar - jnp.abs(u_bar)) * 0.5

        eta_pad_x = jnp.pad(eta, ((0, 0), (1, 1)))
        eta_L = eta_pad_x[:, :-1]
        eta_R = eta_pad_x[:, 1:]

        h_pad_x = jnp.pad(state.h, ((0, 0), (1, 1)), mode="edge")
        h_avg_x = (h_pad_x[:, :-1] + h_pad_x[:, 1:]) * 0.5

        flux_x = (u_p * eta_L + u_n * eta_R) + (u_bar * h_avg_x)

        v_p = (v_bar + jnp.abs(v_bar)) * 0.5
        v_n = (v_bar - jnp.abs(v_bar)) * 0.5

        eta_pad_y = jnp.pad(eta, ((1, 1), (0, 0)))
        eta_D = eta_pad_y[:-1, :]
        eta_U = eta_pad_y[1:, :]

        h_pad_y = jnp.pad(state.h, ((1, 1), (0, 0)), mode="edge")
        h_avg_y = (h_pad_y[:-1, :] + h_pad_y[1:, :]) * 0.5

        flux_y = (v_p * eta_D + v_n * eta_U) + (v_bar * h_avg_y)

        vol_avail = D * (params.dx * params.dy)
        max_out = vol_avail * 0.95

        q_out_x = (
            jnp.maximum(0.0, flux_x[:, 1:]) * params.dy
            + jnp.maximum(0.0, -flux_x[:, :-1]) * params.dy
        )
        q_out_y = (
            jnp.maximum(0.0, flux_y[1:, :]) * params.dx
            + jnp.maximum(0.0, -flux_y[:-1, :]) * params.dx
        )

        total_out_dt = (q_out_x + q_out_y) * params.dt
        factor = jnp.minimum(1.0, max_out / (total_out_dt + 1e-12))

        fact_pad_x = jnp.pad(factor, ((0, 0), (1, 1)), constant_values=1.0)
        limit_x = jnp.where(flux_x > 0, fact_pad_x[:, :-1], fact_pad_x[:, 1:])
        flux_x_lim = flux_x * limit_x

        fact_pad_y = jnp.pad(factor, ((1, 1), (0, 0)), constant_values=1.0)
        limit_y = jnp.where(flux_y > 0, fact_pad_y[:-1, :], fact_pad_y[1:, :])
        flux_y_lim = flux_y * limit_y

        dflux_x = (flux_x_lim[:, 1:] - flux_x_lim[:, :-1]) / params.dx
        dflux_y = (flux_y_lim[1:, :] - flux_y_lim[:-1, :]) / params.dy

        eta_new = eta - params.dt * (dflux_x + dflux_y)
        return state.replace(eta=eta_new)

    def compute_omega(self, state: SimState3D, params: SimParams3D) -> SimState3D:
        """Diagnose sigma vertical velocity from continuity, integrated from bottom."""
        D = self.compute_depth(state)
        dsigma = 1.0 / params.nz

        D_pad_x = jnp.pad(D, ((0, 0), (1, 1)), mode="edge")
        D_at_u = (D_pad_x[:, :-1] + D_pad_x[:, 1:]) * 0.5

        D_pad_y = jnp.pad(D, ((1, 1), (0, 0)), mode="edge")
        D_at_v = (D_pad_y[:-1, :] + D_pad_y[1:, :]) * 0.5

        u_bar, v_bar = self.depth_averaged_velocity(state, params)
        flux_x_bar = D_at_u * u_bar
        flux_y_bar = D_at_v * v_bar
        deta_dt = -(
            (flux_x_bar[:, 1:] - flux_x_bar[:, :-1]) / params.dx
            + (flux_y_bar[1:, :] - flux_y_bar[:-1, :]) / params.dy
        )

        def scan_fn(omega_below, k):
            u_k = state.u[k]
            v_k = state.v[k]

            flux_x_k = D_at_u * u_k
            flux_y_k = D_at_v * v_k

            div_k = (
                (flux_x_k[:, 1:] - flux_x_k[:, :-1]) / params.dx
                + (flux_y_k[1:, :] - flux_y_k[:-1, :]) / params.dy
            )
            omega_k = omega_below - (
                (div_k + deta_dt) * dsigma / jnp.maximum(D, params.min_depth)
            )
            return omega_k, omega_k

        indices = jnp.arange(params.nz - 1, -1, -1)
        omega_bottom = jnp.zeros((params.ny, params.nx))

        _, omega_interfaces = jax.lax.scan(scan_fn, omega_bottom, indices)
        omega_interfaces = omega_interfaces[::-1]

        omega_full = jnp.concatenate([omega_interfaces, omega_bottom[None, :, :]], axis=0)
        return state.replace(omega=omega_full)
