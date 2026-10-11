from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from breakwater_config import BreakwaterConfig
from breakwater_setup import create_initial_state, create_params, init_soliton_3d
from fish_farm_dynamics import CageDynamicsConfig, create_single_cage_dynamics
from solver_3d import Solver3D


class ForwardSimulation3D:
    """Forward hydrodynamic runner for the breakwater example."""

    def __init__(
        self,
        params=None,
        solver=None,
        farm_layout=None,
        move_cage=True,
        cage_dynamics_config=None,
    ):
        self.params = params or create_params()
        self.solver = solver or Solver3D(self.params)
        self.farm_layout = farm_layout
        self.move_cage = move_cage
        self.cage_dynamics_config = cage_dynamics_config

    def run(self, steps=8000, save_interval=200):
        state = create_initial_state(self.params)
        state = init_soliton_3d(state, self.params)
        farm_masks = None
        cage_model = None
        cage_state = None
        if self.farm_layout is not None:
            farm_masks = self.farm_layout.build_masks(self.params, h=state.h)
            if self.move_cage:
                cage_model, cage_state = create_single_cage_dynamics(
                    self.farm_layout,
                    self.params,
                    state.h,
                    config=self.cage_dynamics_config,
                )

        print(f"Running 3D simulation: {BreakwaterConfig.NX}x{BreakwaterConfig.NY}x{BreakwaterConfig.NZ} grid, {steps} steps")
        print(f"  dt={BreakwaterConfig.DT}, dx={BreakwaterConfig.DX}, H0={BreakwaterConfig.H0}")

        snapshots = []
        solver = self.solver

        @partial(jax.jit, static_argnums=(1,))
        def multi_step_water(state, n_steps):
            def body(carry, _):
                return solver.step(carry), None

            final_state, _ = jax.lax.scan(body, state, None, length=n_steps)
            return final_state

        if cage_model is not None:
            @partial(jax.jit, static_argnums=(2,))
            def multi_step_coupled(water_state, structure_state, n_steps):
                def body(carry, _):
                    water, cage = carry
                    # Keep application physics outside Solver3D: water first,
                    # then a one-way structural update from the new flow field.
                    water = solver.step(water)
                    cage = cage_model.step(cage, water)
                    return (water, cage), None

                (water_state, structure_state), _ = jax.lax.scan(
                    body,
                    (water_state, structure_state),
                    None,
                    length=n_steps,
                )
                return water_state, structure_state

        n_chunks = steps // save_interval
        for chunk in range(n_chunks):
            if cage_model is None:
                state = multi_step_water(state, save_interval)
            else:
                state, cage_state = multi_step_coupled(
                    state,
                    cage_state,
                    save_interval,
                )
            step = (chunk + 1) * save_interval
            snapshot = {
                "eta": np.array(state.eta),
                "u_all": np.array(state.u),
                "v_all": np.array(state.v),
                "omega": np.array(state.omega),
                "step": step,
                "time": step * self.params.dt,
            }
            if farm_masks is not None:
                snapshot["farm_interior_2d"] = np.array(farm_masks.interior_2d)
                snapshot["farm_net_3d"] = np.array(farm_masks.net_3d)
                snapshot["farm_cage_id_3d"] = np.array(farm_masks.cage_id_3d)
            if cage_model is not None:
                topology = cage_model.topology
                snapshot.update({
                    "cage_positions": np.array(cage_state.positions),
                    "cage_velocities": np.array(cage_state.velocities),
                    "cage_initial_positions": np.array(cage_model.initial_positions),
                    "cage_triangles": topology.triangles,
                    "cage_edges": topology.edges,
                    "cage_ring_node_ids": topology.ring_node_ids,
                    "cage_top_node_ids": topology.top_node_ids,
                    "cage_sinker_node_ids": topology.sinker_node_ids,
                    "cage_mooring_node_ids": topology.mooring_node_ids,
                    "cage_anchors": topology.anchors,
                })
            snapshots.append(snapshot)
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


def run_simulation(
    steps=8000,
    save_interval=200,
    farm_layout=None,
    move_cage=True,
    cage_dynamics_config: CageDynamicsConfig | None = None,
):
    return ForwardSimulation3D(
        farm_layout=farm_layout,
        move_cage=move_cage,
        cage_dynamics_config=cage_dynamics_config,
    ).run(
        steps=steps,
        save_interval=save_interval,
    )
