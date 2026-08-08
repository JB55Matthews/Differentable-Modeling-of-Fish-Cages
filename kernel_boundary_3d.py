import jax
import jax.numpy as jnp

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class BoundaryKernels3D:
    """Wet/dry masking and no-normal-flow wall boundary kernels."""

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
        """No-normal-flow wall boundaries: u=0 at x walls, v=0 at y walls."""
        u = state.u.at[:, :, 0].set(0.0).at[:, :, -1].set(0.0)
        v = state.v.at[:, 0, :].set(0.0).at[:, -1, :].set(0.0)
        return state.replace(u=u, v=v)

    def wet_velocity_masks(self, state: SimState3D, params: SimParams3D):
        D = state.h + state.eta
        is_wet = (D > params.min_depth).astype(state.eta.dtype)
        wet_pad_x = jnp.pad(is_wet, ((0, 0), (1, 1)))
        mask_x = jnp.maximum(wet_pad_x[:, :-1], wet_pad_x[:, 1:])
        wet_pad_y = jnp.pad(is_wet, ((1, 1), (0, 0)))
        mask_y = jnp.maximum(wet_pad_y[:-1, :], wet_pad_y[1:, :])
        return mask_x, mask_y
