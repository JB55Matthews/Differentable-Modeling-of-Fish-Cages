import jax.numpy as jnp
from typing import Callable, Optional, Any

from sim_params import SimParams
from sim_state import SimState
from utils import get_5point_stencil_features
from kernels_2d import kernels_2d

class Solver:
    def __init__(self, params: SimParams, feature_fn: Optional[Callable] = None, use_smooth_wet_dry: bool = False):
        self.params = params
        self.use_smooth_wet_dry = use_smooth_wet_dry # Store the flag

        if feature_fn is None:
            self.feature_fn = get_5point_stencil_features
        else:
            self.feature_fn = feature_fn

        if self.params.is_2d:
            self.kernels = kernels_2d()
            self._apply_forcing_impl = self._apply_forcing_2d

    # @jax.jit
    def step_hydrostatic(self, state: SimState) -> SimState:
        """
        Base physics predictor (agnostic of dimensionality).
        """
        if self.params.is_2d:
            s1 = self.kernels.update_wet_dry(state, self.params, smooth=self.use_smooth_wet_dry)
        else:
            s1 = self.kernels.update_wet_dry(state, self.params) # 1D fallback

        s2 = self.kernels.update_continuity(s1, self.params)
        return self.kernels.predict_momentum(s2, self.params)

    # @jax.jit
    def step_non_hydrostatic(self, state: SimState) -> SimState:
        """
        Full non-hydrostatic step (predictor-corrector).
        """
        # Predictor (Hydrostatic)
        state_correction = self.step_hydrostatic(state)

        # Corrector (Poisson solve)
        return self.kernels.solve_pressure_correction(state, state_correction, self.params)

    # @jax.jit
    def apply_forcing(self, state: SimState, forcing: jnp.ndarray) -> SimState:
        """
        API to apply a momentum source term to the state.
        For training loops where you calculate 'forcing' externally.
        """
        return self._apply_forcing_impl(state, forcing)

    # @jax.jit
    def step(self,
             state: SimState,
             correction_fn: Optional[Callable[[Any, jnp.ndarray], jnp.ndarray]] = None,
             correction_params: Any = None) -> SimState:
        """
        Unified step function (physics + optional correction).
        Flow:
        1. Hydrostatic predictor -> u*
        2. (Optional) Poisson solver -> u** (Standard physics)
        3. (Optional) NN correction -> u*** (Residual error fix)
        """

        # Physics step (predictor)
        state_correction = self.step_hydrostatic(state)

        # Non-hydrostatic step (corrector) -> Optional!
        if self.params.use_nh:
            # This needs both the old and new state
            state_correction = self.kernels.solve_pressure_correction(state, state_correction, self.params)

        # Neural Correction
        if correction_fn is not None:
            feats = self.feature_fn(state_correction, self.params)
            # Evaluate model internally
            forcing = correction_fn(correction_params, feats)
            # Apply using the shared logic
            return self._apply_forcing_impl(state_correction, forcing)

        # Return final state
        return state_correction


    # @jax.jit
    def _apply_forcing_1d(self, state, accel_c):
        """
        Applies acceleration to 1D state.
        Args:
            accel_c: Cell-centered acceleration [m/s^2] (Batch, 1) or (nx,)
        """
        accel_c = accel_c.squeeze()

        # Global Conservation (Zero mean) -> Causes issues with open boundaries
        # so we toggle this off for now!
        # accel_c = accel_c - jnp.mean(accel_c)

        # Interpolate Center -> Interface
        accel_pad = jnp.pad(accel_c, (1, 1), mode='constant')
        accel_i = 0.5 * (accel_pad[:-1] + accel_pad[1:])

        # Masking
        wet_mask = state.is_wet
        u_mask = jnp.pad(wet_mask, (1, 1))[:-1] * jnp.pad(wet_mask, (1, 1))[1:]

        # Update
        u_corr = state.u + (self.params.dt * accel_i * u_mask)

        return state.replace(u=u_corr)

    # @jax.jit
    def _apply_forcing_2d(self, state, corrections):
        """
        Applies acceleration to 2D state.
        """
        if isinstance(corrections, (tuple, list)):
            accel_u, accel_v = corrections
        else:
            accel_u = corrections[..., 0]
            accel_v = corrections[..., 1]

        # Zero Mean -> Causes issues with open boundaries
        # so we toggle this off for now!
        # accel_u = accel_u - jnp.mean(accel_u)
        # accel_v = accel_v - jnp.mean(accel_v)

        wet_mask = state.is_wet
        dt = self.params.dt

        # Correct U
        accel_u_pad = jnp.pad(accel_u, ((0,0), (1,1)), mode='constant')
        accel_u_i = 0.5 * (accel_u_pad[:, :-1] + accel_u_pad[:, 1:])
        u_mask = jnp.pad(wet_mask, ((0,0), (1,1)))[:, :-1] * jnp.pad(wet_mask, ((0,0), (1,1)))[:, 1:]
        u_final = state.u + (dt * accel_u_i * u_mask)

        # Correct V
        accel_v_pad = jnp.pad(accel_v, ((1,1), (0,0)), mode='constant')
        accel_v_i = 0.5 * (accel_v_pad[:-1, :] + accel_v_pad[1:, :])
        v_mask = jnp.pad(wet_mask, ((1,1), (0,0)))[:-1, :] * jnp.pad(wet_mask, ((1,1), (0,0)))[1:, :]
        v_final = state.v + (dt * accel_v_i * v_mask)

        return state.replace(u=u_final, v=v_final)