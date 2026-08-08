from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from breakwater_config import BreakwaterConfig
from breakwater_setup import create_initial_state, create_params, init_soliton_3d
from solver_3d import Solver3D


class ForwardSimulation3D:
    """Forward hydrodynamic runner for the breakwater example."""

    def __init__(self, params=None, solver=None):
        self.params = params or create_params()
        self.solver = solver or Solver3D(self.params)

    def run(self, steps=8000, save_interval=200):
        state = create_initial_state(self.params)
        state = init_soliton_3d(state, self.params)

        print(f"Running 3D simulation: {BreakwaterConfig.NX}x{BreakwaterConfig.NY}x{BreakwaterConfig.NZ} grid, {steps} steps")
        print(f"  dt={BreakwaterConfig.DT}, dx={BreakwaterConfig.DX}, H0={BreakwaterConfig.H0}")

        snapshots = []
        solver = self.solver

        @partial(jax.jit, static_argnums=(1,))
        def multi_step(state, n_steps):
            def body(carry, _):
                return solver.step(carry), None

            final_state, _ = jax.lax.scan(body, state, None, length=n_steps)
            return final_state

        n_chunks = steps // save_interval
        for chunk in range(n_chunks):
            state = multi_step(state, save_interval)
            snapshots.append({
                "eta": np.array(state.eta),
                "u_all": np.array(state.u),
                "v_all": np.array(state.v),
                "omega": np.array(state.omega),
                "step": (chunk + 1) * save_interval,
            })
            max_eta = float(jnp.max(jnp.abs(state.eta)))
            max_u = float(jnp.max(jnp.abs(state.u)))
            print(
                f"  Step {(chunk + 1) * save_interval:5d} | "
                f"max|eta|={max_eta:.4f} | max|u|={max_u:.4f}"
            )

            if max_eta > 50.0 or jnp.isnan(max_eta):
                print("  DIVERGED - stopping.")
                snapshots.pop()
                break

        return snapshots, self.params


def run_simulation(steps=8000, save_interval=200):
    return ForwardSimulation3D().run(steps=steps, save_interval=save_interval)
