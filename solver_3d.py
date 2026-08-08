from functools import partial

import jax
from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D
from kernels_3d import Kernels3D


class Solver3D:
    """3D hydrostatic solver using sigma coordinates.

    Single-step unsplit integration:
    1. Update wet/dry mask
    2. Compute pressure gradient (barotropic)
    3. Horizontal advection
    4. Vertical advection (using omega from previous step)
    5. Vertical diffusion
    6. Update velocities
    7. Update free surface (continuity)
    8. Diagnose omega for next step
    9. Boundary conditions
    """

    def __init__(self, params: SimParams3D):
        self.params = params
        self.kernels = Kernels3D()

    # Core hydrodynamic update sequence; application physics should wrap this.
    @partial(jax.jit, static_argnums=0)
    def step(self, state: SimState3D) -> SimState3D:
        p = self.params
        k = self.kernels

        # Wet/dry
        state = k.update_wet_dry(state, p)

        # Pressure gradient
        pg_u, pg_v = k.pressure_gradient(state, p)

        # Horizontal advection
        hadv_u = k.horizontal_advection_u(state, p)
        hadv_v = k.horizontal_advection_v(state, p)

        # Vertical advection
        vadv_u, vadv_v = k.vertical_advection(state, p)

        # Vertical diffusion
        visc_u, visc_v = k.vertical_diffusion(state, p)

        # Update velocities
        u_new = state.u + p.dt * (hadv_u + vadv_u + pg_u + visc_u)
        v_new = state.v + p.dt * (hadv_v + vadv_v + pg_v + visc_v)

        # Apply wet mask to velocities
        mask_x, mask_y = k.wet_velocity_masks(state, p)
        u_new = u_new * mask_x[None, :, :]
        v_new = v_new * mask_y[None, :, :]

        state = state.replace(u=u_new, v=v_new)

        # Boundary conditions
        state = k.apply_boundary_conditions(state, p)

        # Update free surface
        state = k.update_free_surface(state, p)

        # Diagnose omega
        state = k.compute_omega(state, p)

        return state
