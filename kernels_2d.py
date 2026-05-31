import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab

from sim_params import SimParams
from sim_state import SimState

class kernels_2d:

  # --- Solvers ---
  def solve_poisson_2d_iterative(self, lhs_operator, rhs, x0, M=None, tol=1e-5, maxiter=100):
      x_final, _ = bicgstab(lhs_operator, rhs, x0=x0, M=M, tol=tol, maxiter=maxiter)
      return x_final

  # --- Physics Components ---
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

  def update_wet_dry(self, state: SimState, params: SimParams, smooth: bool = False, steepness: float = 100.0) -> SimState:
      # Follows Section 3.3 of the paper
      D = state.h + state.zeta

      if smooth:
          # Continuously differentiable approximation for backpropagation
          new_wet = jax.nn.sigmoid(steepness * (D - params.min_depth))
      else:
          # Standard abrupt boolean transition (Original behavior)
          new_wet = (D > params.min_depth).astype(state.h.dtype)

      return state.replace(is_wet=new_wet)

  def predict_momentum(self, state: SimState, params: SimParams) -> SimState:
      # Predictor step for hydrostatic momentum, Eqns. (18) and (19)
      u, v = state.u, state.v
      dx, dy = params.dx, params.dy

      # Advective Speeds
      # MCA or standard, Eqns. (20) and (23)
      if params.use_mca > 0:
          Up_u, Un_u = self.compute_mca_flux_axis(u, state.zeta, state.h, axis=1)
          Vp_v, Vn_v = self.compute_mca_flux_axis(v, state.zeta, state.h, axis=0)
      else:
          # Standard upwind, Eqn. (14)
          Up_u = (u + jnp.abs(u)) * 0.5
          Un_u = (u - jnp.abs(u)) * 0.5
          Vp_v = (v + jnp.abs(v)) * 0.5
          Vn_v = (v - jnp.abs(v)) * 0.5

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

      # Semi-implicit friction
      # Friction terms of Eqns. (18) and (19)
      D_safe = jnp.maximum(state.h + state.zeta, 0.0)

      # Calculate depth at u face
      h_at_u = (jnp.pad(state.h, ((0,0),(1,1)), mode='edge')[:, :-1] +
                jnp.pad(state.h, ((0,0),(1,1)), mode='edge')[:, 1:]) * 0.5
      z_at_u = (z_pad_x[:, :-1] + z_pad_x[:, 1:]) * 0.5
      D_u = jnp.maximum(h_at_u + z_at_u, 1e-4) # Floor to avoid NaN

      # Calculate depth at v face
      h_at_v = (jnp.pad(state.h, ((1,1),(0,0)), mode='edge')[:-1, :] +
                jnp.pad(state.h, ((1,1),(0,0)), mode='edge')[1:, :]) * 0.5
      z_at_v = (z_pad_y[:-1, :] + z_pad_y[1:, :]) * 0.5
      D_v = jnp.maximum(h_at_v + z_at_v, 1e-4)

      # Handling spatially varying friction
      # If params.n_roughness is an array (ny, nx), interpolate to faces.
      # If it is a scalar, broadcast.
      n_val = params.n_roughness
      if hasattr(n_val, 'ndim') and n_val.ndim == 2:
          # Interpolate n from cell centers to u-faces (x-axis)
          n_pad_x = jnp.pad(n_val, ((0,0),(1,1)), mode='edge')
          n_at_u = (n_pad_x[:, :-1] + n_pad_x[:, 1:]) * 0.5

          # Interpolate n from cell centers to v-faces (y-axis)
          n_pad_y = jnp.pad(n_val, ((1,1),(0,0)), mode='edge')
          n_at_v = (n_pad_y[:-1, :] + n_pad_y[1:, :]) * 0.5
      else:
          n_at_u = n_val
          n_at_v = n_val

      # k = g * n^2 * |U| / D^(4/3)
      k_fric_u = params.g * (n_at_u**2) * jnp.abs(u) / (D_u**(4/3))
      k_fric_v = params.g * (n_at_v**2) * jnp.abs(v) / (D_v**(4/3))

      # Apply forces (advection + gravity)
      u_forcing = u + params.dt * (adv_u - params.g * grad_zeta_x)
      v_forcing = v + params.dt * (adv_v - params.g * grad_zeta_y)

      # Apply friction semi-implicitly: u_new = u_forcing / (1 + dt * k_fric_u)
      u_new = u_forcing / (1.0 + params.dt * k_fric_u)
      v_new = v_forcing / (1.0 + params.dt * k_fric_v)

      # Boundary conditions
      if params.boundary_type == 1:
          u_new = u_new.at[:, 0].set(0.0).at[:, -1].set(0.0)
          v_new = v_new.at[0, :].set(0.0).at[-1, :].set(0.0)

      # Masking
      is_wet_fresh = (D_safe > params.min_depth).astype(state.h.dtype)

      wet_pad_x = jnp.pad(is_wet_fresh, ((0,0),(1,1)))
      mask_x = jnp.maximum(wet_pad_x[:, :-1], wet_pad_x[:, 1:])

      wet_pad_y = jnp.pad(is_wet_fresh, ((1,1),(0,0)))
      mask_y = jnp.maximum(wet_pad_y[:-1, :], wet_pad_y[1:, :])

      return state.replace(u=u_new * mask_x, v=v_new * mask_y)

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

  def compute_bottom_velocity_2d(self, state: SimState, params: SimParams):
      """
      Computes w_b (vertical velocity at bottom) using upwinding
      based on Eqn. (33) of the paper.
      Uses stateOld (Time m).
      """
      dx, dy = params.dx, params.dy

      # Cell-centered velocities (Time m)
      # Assuming u is (ny, nx+1) and v is (ny+1, nx)
      u_c = (state.u[:, :-1] + state.u[:, 1:]) * 0.5
      v_c = (state.v[:-1, :] + state.v[1:, :]) * 0.5

      # Upwinding selectors
      u_p = (u_c + jnp.abs(u_c)) * 0.5
      u_n = (u_c - jnp.abs(u_c)) * 0.5

      v_p = (v_c + jnp.abs(v_c)) * 0.5
      v_n = (v_c - jnp.abs(v_c)) * 0.5

      # Gradients of h (Bathymetry)
      # X-direction gradients
      dh_x_raw = state.h[:, 1:] - state.h[:, :-1]
      dh_dx_back = jnp.pad(dh_x_raw, ((0,0),(1,0))) / dx
      dh_dx_fwd  = jnp.pad(dh_x_raw, ((0,0),(0,1))) / dx

      # Y-direction gradients
      dh_y_raw = state.h[1:, :] - state.h[:-1, :]
      dh_dy_back = jnp.pad(dh_y_raw, ((1,0),(0,0))) / dy
      dh_dy_fwd  = jnp.pad(dh_y_raw, ((0,1),(0,0))) / dy

      # Assemble w_b
      term_x = u_p * dh_dx_back + u_n * dh_dx_fwd
      term_y = v_p * dh_dy_back + v_n * dh_dy_fwd

      w_b = -(term_x + term_y)

      return w_b

  def solve_pressure_correction(self, stateOld: SimState, state: SimState, params: SimParams) -> SimState:
      """
      Non-hydrostatic pressure correction (2D).

      Args:
          stateOld: State at time m (Used for Geometry D, A, B and w_b)
          state:    State at time m+1* (Predictor, used for Div(U))
      """
      nx, ny = params.nx, params.ny
      dt, dx, dy, rho = params.dt, params.dx, params.dy, params.rho

      # --- Geometry Setup (Using stateOld / Time m) ---
      D_old = jnp.maximum(stateOld.zeta + stateOld.h, 0.0)
      D_safe = jnp.maximum(D_old, 1e-3)

      # Coefficient A (X-interfaces)
      denom_x = jnp.maximum(D_old[:, :-1] + D_old[:, 1:], 1e-4)
      dz_dh_x = (stateOld.zeta[:, 1:] - stateOld.h[:, 1:]) - (stateOld.zeta[:, :-1] - stateOld.h[:, :-1])
      A_int = dz_dh_x / denom_x
      A_full = jnp.pad(A_int, ((0,0), (1,1)), mode='constant') # Pad to match u-faces (0 to nx)

      # Selectors for Cell (j,k)
      A_left = A_full[:, :-1]   # A_{j,k}
      A_right = A_full[:, 1:]   # A_{j+1,k}

      # Coefficient B (Y-interfaces)
      denom_y = jnp.maximum(D_old[:-1, :] + D_old[1:, :], 1e-4)
      dz_dh_y = (stateOld.zeta[1:, :] - stateOld.h[1:, :]) - (stateOld.zeta[:-1, :] - stateOld.h[:-1, :])
      B_int = dz_dh_y / denom_y
      B_full = jnp.pad(B_int, ((1,1), (0,0)), mode='constant') # Pad to match v-faces (0 to ny)

      # Selectors for Cell (j,k)
      B_bottom = B_full[:-1, :] # B_{j,k} (using paper's k-1 notation relative to center)
      B_top = B_full[1:, :]     # B_{j,k+1}

      coeff_x = dt / (2 * rho * dx**2)
      coeff_y = dt / (2 * rho * dy**2)

      # --- Bottom Velocity w_b ---
      # Must use stateOld for w_b_new calculation to match Eqn (33) input requirements
      w_b_new = self.compute_bottom_velocity_2d(self, stateOld, params)
      w_b_old = stateOld.w_b # w_b^m

      # --- Matrix Construction ---
      #
      # Main Diagonal
      PC = coeff_x * ((1 + A_left) + (1 - A_right)) + \
          coeff_y * ((1 + B_bottom) + (1 - B_top)) + \
          (2 * dt) / (rho * D_safe**2)

      # Off-diagonals
      # PL: term for q_{j-1,k} -> Coeff is (-1 + A_{j,k})
      PL = coeff_x * (-1 + A_left)
      # PR: term for q_{j+1,k} -> Coeff is (-1 - A_{j+1,k})
      PR = coeff_x * (-1 - A_right)
      # PB: term for q_{j,k-1} -> Coeff is (-1 + B_{j,k})
      PB = coeff_y * (-1 + B_bottom)
      # PT: term for q_{j,k+1} -> Coeff is (-1 - B_{j,k+1})
      PT = coeff_y * (-1 - B_top)

      # --- RHS Calculation (Using state / Predictor) ---
      # Divergence of Predictor Velocity
      div_u = (state.u[:, 1:] - state.u[:, :-1]) / dx
      div_v = (state.v[1:, :] - state.v[:-1, :]) / dy

      # Vertical source term (normalized by D^m)
      vertical_term = (state.w_s + w_b_old - 2 * w_b_new) / D_safe

      rhs = -div_u - div_v - vertical_term

      # --- Masking and Solver ---
      # Masking based on D_old (Time m)
      is_wet = (D_old > params.min_depth).astype(state.h.dtype)

      # Handle Boundaries for Mask
      if params.boundary_type == 1: # Wall
          wet_pad = jnp.pad(is_wet, 1, mode='edge')
      else: # Open
          wet_pad = jnp.pad(is_wet, 1, mode='constant', constant_values=0)

      wet_neighbors = wet_pad[1:-1, :-2] + wet_pad[1:-1, 2:] + wet_pad[:-2, 1:-1] + wet_pad[2:, 1:-1]
      is_interface = is_wet * (wet_neighbors < 4.0)

      # Solve mask: Active only if wet and not an interface (simple approach)
      solve_mask = is_wet * (1.0 - is_interface)

      # Apply Mask to Matrix/RHS
      rhs_flat = jnp.where(solve_mask.flatten() > 0.5, rhs.flatten(), 0.0)

      pad_mode = 'edge' if params.boundary_type == 1 else 'constant'
      def matvec(q_flat):
          q_grid = q_flat.reshape((ny, nx))
          q_pad = jnp.pad(q_grid, ((1,1),(1,1)), mode=pad_mode)

          # Apply Stencil
          res = PC * q_grid
          res += PL * q_pad[1:-1, 0:-2] # Left neighbor
          res += PR * q_pad[1:-1, 2:]   # Right neighbor
          res += PB * q_pad[0:-2, 1:-1] # Bottom neighbor
          res += PT * q_pad[2:, 1:-1]   # Top neighbor

          return jnp.where(solve_mask > 0.5, res, q_grid).flatten()
      def preconditioner(x):
          return x / jnp.where(jnp.abs(PC.flatten()) > 1e-12, PC.flatten(), 1.0)

      q0 = stateOld.q.flatten() # Warm start with old pressure
      q_final, _ = bicgstab(matvec, rhs_flat, x0=q0, M=preconditioner,
                            tol=params.tol, maxiter=params.max_iter)
      q_grid = q_final.reshape((ny, nx))

      # --- Corrections ---
      # Update U (Eqn. 29)
      q_pad_x = jnp.pad(q_grid, ((0,0),(1,1)), mode=pad_mode)
      q_avg_x = (q_pad_x[:, :-1] + q_pad_x[:, 1:]) * 0.5
      dq_dx = (q_pad_x[:, 1:] - q_pad_x[:, :-1])

      # Use A_full calculated from stateOld
      # Sliced q_avg_x and dq_dx to match A_full[:, 1:-1] (Interior faces)
      u_corr = -(dt / (rho * dx)) * (A_full[:, 1:-1] * q_avg_x[:, 1:-1] + 0.5 * dq_dx[:, 1:-1])

      # Update V (Eqn. 30)
      q_pad_y = jnp.pad(q_grid, ((1,1),(0,0)), mode=pad_mode)
      q_avg_y = (q_pad_y[:-1, :] + q_pad_y[1:, :]) * 0.5
      dq_dy = (q_pad_y[1:, :] - q_pad_y[:-1, :])

      # Use B_full calculated from stateOld
      # Sliced q_avg_y and dq_dy to match B_full[1:-1, :] (Interior faces)
      v_corr = -(dt / (rho * dy)) * (B_full[1:-1, :] * q_avg_y[1:-1, :] + 0.5 * dq_dy[1:-1, :])

      # Mask corrections
      wet_pad_x = jnp.pad(solve_mask, ((0,0),(1,1)))
      mask_u = jnp.maximum(wet_pad_x[:, :-1], wet_pad_x[:, 1:])

      wet_pad_y = jnp.pad(solve_mask, ((1,1),(0,0)))
      mask_v = jnp.maximum(wet_pad_y[:-1, :], wet_pad_y[1:, :])

      u_final = state.u.at[:, 1:-1].add(u_corr * mask_u[:, 1:-1])
      v_final = state.v.at[1:-1, :].add(v_corr * mask_v[1:-1, :])

      # Update w_s (Eqn. 32)
      dw_b = w_b_new - w_b_old
      w_new = state.w_s - dw_b + (2 * dt / (rho * D_safe)) * q_grid * solve_mask

      return state.replace(u=u_final, v=v_final, q=q_grid, w_s=w_new, w_b=w_b_new)

  def update_tracer(self, state: SimState, params: SimParams, source_field: jnp.ndarray = 0.0) -> SimState:
      """
      Upwind advection and central-difference diffusion for a passive tracer.
      Assumes state has a `.c` attribute.
      """
      C = state.c
      U, V = state.u, state.v
      dx, dy, dt = params.dx, params.dy, params.dt
      K = 0.1  # Diffusion coefficient (m^2/s)

      # Cell-centered velocities
      u_c = (U[:, :-1] + U[:, 1:]) * 0.5
      v_c = (V[:-1, :] + V[1:, :]) * 0.5

      # Upwind selectors
      u_p, u_n = (u_c + jnp.abs(u_c)) * 0.5, (u_c - jnp.abs(u_c)) * 0.5
      v_p, v_n = (v_c + jnp.abs(v_c)) * 0.5, (v_c - jnp.abs(v_c)) * 0.5

      # Gradients
      C_pad_x = jnp.pad(C, ((0,0), (1,1)), mode='edge')
      dc_dx_back = (C - C_pad_x[:, :-2]) / dx
      dc_dx_fwd  = (C_pad_x[:, 2:] - C) / dx

      C_pad_y = jnp.pad(C, ((1,1), (0,0)), mode='edge')
      dc_dy_back = (C - C_pad_y[:-2, :]) / dy
      dc_dy_fwd  = (C_pad_y[2:, :] - C) / dy

      adv_x = u_p * dc_dx_back + u_n * dc_dx_fwd
      adv_y = v_p * dc_dy_back + v_n * dc_dy_fwd

      # Diffusion
      d2c_dx2 = (C_pad_x[:, 2:] - 2*C + C_pad_x[:, :-2]) / (dx**2)
      d2c_dy2 = (C_pad_y[2:, :] - 2*C + C_pad_y[:-2, :]) / (dy**2)
      diffusion = K * (d2c_dx2 + d2c_dy2)

      # Integration
      C_new = C + dt * (-adv_x - adv_y + diffusion) + (dt * source_field)

      # Mask out dry land and prevent negative concentrations
      return state.replace(c=jnp.maximum(C_new, 0.0) * state.is_wet)