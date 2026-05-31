from functools import partial

import jax
import jax.numpy as jnp

from sim_params import SimParams
from sim_state import SimState

class kernels_2d:

  # --- Physics Components ---
  @partial(jax.jit, static_argnums=0, static_argnames=("axis",))
  def compute_mca_flux_axis(self, u_vec, z_vec, h_vec, axis=1):
      """
      Vectorized MCA Flux, Eqns. (22)-(25).
      """
      if axis == 0:
          u_vec = u_vec.T
          z_vec = z_vec.T
          h_vec = h_vec.T

      # u neighbors
      u_jm1 = u_vec[:, :-2]
      u_j   = u_vec[:, 1:-1]
      u_jp1 = u_vec[:, 2:]

      # Effective Depth D must be non-negative
      D = jnp.maximum(h_vec + z_vec, 0.0)

      D_L = D[:, :-1]
      D_R = D[:, 1:]
      denom = jnp.maximum(D_L + D_R, 1e-4) # Denominator of Eqn. (21)

      # Positive flux, Eqns. (22a), (25a)
      avg_u_left = (u_jm1 + u_j) * 0.5
      z_centered_L = (z_vec[:, :-1] + z_vec[:, 1:]) * 0.5
      term_z_L = jnp.where(u_jm1 > 0, z_centered_L, z_vec[:, :-1])
      flu_p = avg_u_left * jnp.maximum(h_vec[:, :-1] + term_z_L, 0.0)

      # Negative flux, Eqns. (22b), (25b)
      avg_u_right = (u_j + u_jp1) * 0.5
      z_centered_R = (z_vec[:, :-1] + z_vec[:, 1:]) * 0.5
      term_z_R = jnp.where(u_jp1 < 0, z_centered_R, z_vec[:, 1:])
      flu_n = avg_u_right * jnp.maximum(h_vec[:, 1:] + term_z_R, 0.0)

      # Normalized velocities, Eqns. (21) and (24)
      u_hat_p = (2 * flu_p) / denom
      u_hat_n = (2 * flu_n) / denom

      # Advective speeds, Eqns. (20) and (23)
      Up_int = (u_hat_p + jnp.abs(u_hat_p)) * 0.5
      Un_int = (u_hat_n - jnp.abs(u_hat_n)) * 0.5

      # Pad back to match grid size
      Up = jnp.pad(Up_int, ((0,0), (1,1)), mode='edge')
      Un = jnp.pad(Un_int, ((0,0), (1,1)), mode='edge')

      if axis == 0:
          Up = Up.T
          Un = Un.T

      return Up, Un

  @partial(jax.jit, static_argnums=0)
  def update_wet_dry(self, state: SimState, params: SimParams, steepness: float = 100.0) -> SimState:
      # Follows Section 3.3 of the paper
      D = state.h + state.zeta
      new_wet = jax.nn.sigmoid(steepness * (D - params.min_depth))
      return state.replace(is_wet=new_wet)

  @partial(jax.jit, static_argnums=0)
  def predict_momentum(self, state: SimState, params: SimParams) -> SimState:
      # Predictor step for hydrostatic momentum, Eqns. (18) and (19)
      u, v = state.u, state.v
      dx, dy = params.dx, params.dy

      # Advective Speeds, Eqns. (20) and (23)
      Up_u, Un_u = self.compute_mca_flux_axis(u, state.zeta, state.h, axis=1)
      Vp_v, Vn_v = self.compute_mca_flux_axis(v, state.zeta, state.h, axis=0)

      # Gradients and cross-terms (standard discretization)
      u_pad_x = jnp.pad(u, ((0,0), (1,1)), mode='edge')
      du_L = u - u_pad_x[:, :-2]
      du_R = u_pad_x[:, 2:] - u

      v_pad_y = jnp.pad(v, ((1,1), (0,0)), mode='edge')
      dv_D = v - v_pad_y[:-2, :]
      dv_U = v_pad_y[2:, :] - v

      # Terms involving Up/Un, Eqn. (18)
      term_u_long = (Up_u * du_L + Un_u * du_R) / dx
      # Terms involving Vp/Vn, Eqn. (19)
      term_v_long = (Vp_v * dv_D + Vn_v * dv_U) / dy

      # Cross Terms (Simplification of Eqns. (18) and (19) cross terms using averaged velocities)
      # This matches the implementation description "Average values of U and V are used"
      v_c = (v[:-1, :] + v[1:, :]) * 0.5
      v_c_pad = jnp.pad(v_c, ((0,0), (1,1)), mode='edge')
      v_at_u = (v_c_pad[:, :-1] + v_c_pad[:, 1:]) * 0.5

      u_c = (u[:, :-1] + u[:, 1:]) * 0.5
      u_c_pad = jnp.pad(u_c, ((1,1), (0,0)), mode='edge')
      u_at_v = (u_c_pad[:-1, :] + u_c_pad[1:, :]) * 0.5

      u_pad_y = jnp.pad(u, ((1,1), (0,0)), mode='edge')
      du_dy_D = u - u_pad_y[:-2, :]
      du_dy_U = u_pad_y[2:, :] - u

      v_pad_x = jnp.pad(v, ((0,0), (1,1)), mode='edge')
      dv_dx_L = v - v_pad_x[:, :-2]
      dv_dx_R = v_pad_x[:, 2:] - v

      term_u_cross = jnp.where(v_at_u > 0, du_dy_D, du_dy_U) * v_at_u / dy
      term_v_cross = jnp.where(u_at_v > 0, dv_dx_L, dv_dx_R) * u_at_v / dx

      adv_u = -(term_u_long + term_u_cross)
      adv_v = -(term_v_cross + term_v_long)

      # Pressure gradient, Eqns. (18) and (19)
      z_pad_x = jnp.pad(state.zeta, ((0,0), (1,1)), mode='edge')
      grad_zeta_x = (z_pad_x[:, 1:] - z_pad_x[:, :-1]) / params.dx

      z_pad_y = jnp.pad(state.zeta, ((1,1), (0,0)), mode='edge')
      grad_zeta_y = (z_pad_y[1:, :] - z_pad_y[:-1, :]) / params.dy

      D_safe = jnp.maximum(state.h + state.zeta, 0.0)

      # Apply forces (advection + gravity)
      u_new = u + params.dt * (adv_u - params.g * grad_zeta_x)
      v_new = v + params.dt * (adv_v - params.g * grad_zeta_y)

      # Boundary conditions
      u_new = u_new.at[:, 0].set(0.0).at[:, -1].set(0.0)
      v_new = v_new.at[0, :].set(0.0).at[-1, :].set(0.0)

      # Masking
      is_wet_fresh = (D_safe > params.min_depth).astype(state.h.dtype)

      wet_pad_x = jnp.pad(is_wet_fresh, ((0,0),(1,1)))
      mask_x = jnp.maximum(wet_pad_x[:, :-1], wet_pad_x[:, 1:])

      wet_pad_y = jnp.pad(is_wet_fresh, ((1,1),(0,0)))
      mask_y = jnp.maximum(wet_pad_y[:-1, :], wet_pad_y[1:, :])

      return state.replace(u=u_new * mask_x, v=v_new * mask_y)

  @partial(jax.jit, static_argnums=0)
  def update_continuity(self, state: SimState, params: SimParams) -> SimState:
      # Integration of continuity equation, Eqn. (12)
      u, v = state.u, state.v
      z, h = state.zeta, state.h
      D = jnp.maximum(h + z, 0.0)

      # Compute Fluxes, Eqn. (13)

      # X-Flux, Eqn. (13a)
      u_p = (u + jnp.abs(u)) * 0.5
      u_n = (u - jnp.abs(u)) * 0.5

      z_pad_x = jnp.pad(z, ((0,0), (1,1)))
      z_L = z_pad_x[:, :-1]
      z_R = z_pad_x[:, 1:]

      h_pad_x = jnp.pad(h, ((0,0), (1,1)), mode='edge')
      h_avg_x = (h_pad_x[:, :-1] + h_pad_x[:, 1:]) * 0.5

      flux_x = (u_p * z_L + u_n * z_R) + (u * h_avg_x)

      # Y-Flux, Eqn. (13b)
      v_p = (v + jnp.abs(v)) * 0.5
      v_n = (v - jnp.abs(v)) * 0.5

      z_pad_y = jnp.pad(z, ((1,1), (0,0)))
      z_D = z_pad_y[:-1, :]
      z_U = z_pad_y[1:, :]

      h_pad_y = jnp.pad(h, ((1,1), (0,0)), mode='edge')
      h_avg_y = (h_pad_y[:-1, :] + h_pad_y[1:, :]) * 0.5

      flux_y = (v_p * z_D + v_n * z_U) + (v * h_avg_y)

      # Flux Limiter (Standard stability control)
      vol_avail = D * (params.dx * params.dy)
      max_out = vol_avail * 0.95

      q_out_x = jnp.maximum(0.0, flux_x[:, 1:]) * params.dy + \
                jnp.maximum(0.0, -flux_x[:, :-1]) * params.dy
      q_out_y = jnp.maximum(0.0, flux_y[1:, :]) * params.dx + \
                jnp.maximum(0.0, -flux_y[:-1, :]) * params.dx

      total_out_dt = (q_out_x + q_out_y) * params.dt

      factor = jnp.minimum(1.0, max_out / (total_out_dt + 1e-12))

      fact_pad_x = jnp.pad(factor, ((0,0),(1,1)), constant_values=1.0)
      limit_x = jnp.where(flux_x > 0, fact_pad_x[:, :-1], fact_pad_x[:, 1:])
      flux_x_lim = flux_x * limit_x

      fact_pad_y = jnp.pad(factor, ((1,1),(0,0)), constant_values=1.0)
      limit_y = jnp.where(flux_y > 0, fact_pad_y[:-1, :], fact_pad_y[1:, :])
      flux_y_lim = flux_y * limit_y

      # Update Zeta, Eqn. (12)
      d_flux_x = (flux_x_lim[:, 1:] - flux_x_lim[:, :-1]) / params.dx
      d_flux_y = (flux_y_lim[1:, :] - flux_y_lim[:-1, :]) / params.dy

      new_zeta = z - params.dt * (d_flux_x + d_flux_y)

      return state.replace(zeta=new_zeta)
