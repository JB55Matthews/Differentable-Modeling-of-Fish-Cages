import jax
import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class BoundaryKernels3D:
    """Wet/dry masking, wall boundaries, and offshore wave radiation."""

    def update_wet_dry(
        self,
        state: SimState3D,
        params: SimParams3D,
        steepness: float = 100.0,
    ) -> SimState3D:
        """Wet/dry mask from total depth D = h + eta."""
        D = state.h + state.eta
        new_wet = jax.nn.sigmoid(steepness * (D - params.min_depth))
        return state.replace(is_wet=new_wet)

    def apply_boundary_conditions(self, state: SimState3D, params: SimParams3D) -> SimState3D:
        """Apply walls or an absorbing characteristic boundary at x=max.

        The open boundary uses the outgoing linear shallow-water relation
        u_n = sqrt(g / h) * eta. A smooth sponge layer immediately upstream
        damps unresolved components before they reach the numerical boundary.
        The x=min and both y boundaries remain impermeable walls.
        """
        open_boundary = jnp.asarray(params.open_x_boundary, dtype=state.eta.dtype)
        width = jnp.maximum(jnp.asarray(params.sponge_cells), 1)
        distance_into_sponge = (
            jnp.arange(params.nx) - (params.nx - params.sponge_cells)
        )
        ramp = jnp.clip(distance_into_sponge / width, 0.0, 1.0) ** 2
        sponge = jnp.exp(-params.sponge_rate * params.dt * ramp)
        sponge = 1.0 + open_boundary * (sponge - 1.0)

        eta = state.eta * sponge[None, :]

        sponge_x_pad = jnp.pad(sponge, (1, 1), mode="edge")
        sponge_u = 0.5 * (sponge_x_pad[:-1] + sponge_x_pad[1:])
        u = state.u * sponge_u[None, None, :]
        v = state.v * sponge[None, None, :]

        u = u.at[:, :, 0].set(0.0)
        boundary_depth = jnp.maximum(state.h[:, -1], params.min_depth)
        outgoing_u = jnp.sqrt(params.g / boundary_depth) * eta[:, -1]
        outgoing_u = jnp.broadcast_to(
            outgoing_u[None, :],
            (params.nz, params.ny),
        )
        right_u = open_boundary * outgoing_u
        u = u.at[:, :, -1].set(right_u)

        v = v.at[:, 0, :].set(0.0).at[:, -1, :].set(0.0)
        return state.replace(eta=eta, u=u, v=v)

    def wet_velocity_masks(self, state: SimState3D, params: SimParams3D):
        D = state.h + state.eta
        is_wet = (D > params.min_depth).astype(state.eta.dtype)
        wet_pad_x = jnp.pad(is_wet, ((0, 0), (1, 1)))
        mask_x = jnp.maximum(wet_pad_x[:, :-1], wet_pad_x[:, 1:])
        wet_pad_y = jnp.pad(is_wet, ((1, 1), (0, 0)))
        mask_y = jnp.maximum(wet_pad_y[:-1, :], wet_pad_y[1:, :])
        return mask_x, mask_y
