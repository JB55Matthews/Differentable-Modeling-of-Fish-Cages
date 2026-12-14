from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from breakwater_config import BreakwaterConfig
from breakwater_setup import create_initial_state, create_params, init_soliton_3d
from fish_farm_diagnostics import FishCageDiagnostics
from fish_farm_dynamics import CageDynamicsConfig, create_single_cage_dynamics
from run_data_archive import save_forward_simulation_archive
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
        initial_wave=True,
    ):
        self.params = params or create_params()
        self.solver = solver or Solver3D(self.params)
        self.farm_layout = farm_layout
        self.move_cage = move_cage
        self.cage_dynamics_config = cage_dynamics_config
        self.initial_wave = initial_wave

    def run(self, steps=8000, save_interval=200, archive_path=None):
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if save_interval <= 0:
            raise ValueError("save_interval must be positive.")

        state = create_initial_state(self.params)
        farm_masks = None
        cage_model = None
        cage_state = None
        cage_diagnostics = None
        initial_cage_diagnostics = None
        if self.farm_layout is not None:
            farm_masks = self.farm_layout.build_masks(self.params, h=state.h)
            if self.move_cage:
                cage_model, cage_state = create_single_cage_dynamics(
                    self.farm_layout,
                    self.params,
                    state.h,
                    config=self.cage_dynamics_config,
                )
                if cage_model.config.equilibrium_steps:
                    print("Equilibrating cage in calm water...")
                    (
                        cage_state,
                        equilibrium_steps,
                        equilibrium_speed,
                        equilibrium_acceleration,
                    ) = cage_model.equilibrate(cage_state, state)
                    settling_steps = int(equilibrium_steps)
                    settling_speed = float(equilibrium_speed)
                    settling_acceleration = float(equilibrium_acceleration)
                    print(
                        f"  Settling steps={settling_steps} | "
                        f"max speed={settling_speed:.3e} m/s | "
                        "max residual acceleration="
                        f"{settling_acceleration:.3e} m/s^2"
                    )
                    if settling_steps == cage_model.config.equilibrium_steps:
                        print("  WARNING: cage equilibration reached its step limit.")
                    cage_model = cage_model.with_initial_state(cage_state)
                    cage_state = cage_model.initial_state()
                cage_diagnostics = FishCageDiagnostics(cage_model)
                initial_cage_diagnostics = cage_diagnostics.evaluate(cage_state)
                print(
                    "  Calm-water cage baseline: "
                    f"volume={float(initial_cage_diagnostics.cage_volume):.2f} m^3, "
                    "max mooring tension="
                    f"{float(jnp.max(initial_cage_diagnostics.mooring_tensions)):.2f} N"
                )

        if self.initial_wave:
            state = init_soliton_3d(state, self.params)
        initial_state = state

        print(f"Running 3D simulation: {BreakwaterConfig.NX}x{BreakwaterConfig.NY}x{BreakwaterConfig.NZ} grid, {steps} steps")
        print(f"  dt={self.params.dt}, dx={self.params.dx}, H0={BreakwaterConfig.H0}")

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
                    diagnostics = cage_diagnostics.evaluate(cage)
                    return (
                        (water, cage),
                        (diagnostics, cage.positions, cage.velocities),
                    )

                (
                    (water_state, structure_state),
                    (diagnostics, position_history, velocity_history),
                ) = jax.lax.scan(
                    body,
                    (water_state, structure_state),
                    None,
                    length=n_steps,
                )
                return (
                    water_state,
                    structure_state,
                    diagnostics,
                    position_history,
                    velocity_history,
                )

        chunk_sizes = [save_interval] * (steps // save_interval)
        if steps % save_interval:
            chunk_sizes.append(steps % save_interval)

        completed_steps = 0
        diverged = False
        for chunk, chunk_size in enumerate(chunk_sizes):
            if cage_model is None:
                state = multi_step_water(state, chunk_size)
            else:
                (
                    state,
                    cage_state,
                    diagnostic_history,
                    cage_position_history,
                    cage_velocity_history,
                ) = multi_step_coupled(state, cage_state, chunk_size)
            previous_step = completed_steps
            completed_steps += chunk_size
            step = completed_steps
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
                diagnostic_times = (
                    np.arange(previous_step + 1, step + 1)
                    * self.params.dt
                )
                mooring_tensions = np.asarray(
                    diagnostic_history.mooring_tensions
                )
                cage_volume = np.asarray(diagnostic_history.cage_volume)
                cage_position_history = np.asarray(cage_position_history)
                cage_velocity_history = np.asarray(cage_velocity_history)
                if chunk == 0:
                    diagnostic_times = np.concatenate([
                        np.array([0.0]),
                        diagnostic_times,
                    ])
                    mooring_tensions = np.concatenate([
                        np.asarray(initial_cage_diagnostics.mooring_tensions)[None, :],
                        mooring_tensions,
                    ])
                    cage_volume = np.concatenate([
                        np.asarray(initial_cage_diagnostics.cage_volume)[None],
                        cage_volume,
                    ])
                    cage_position_history = np.concatenate([
                        np.asarray(cage_model.initial_positions)[None, :, :],
                        cage_position_history,
                    ])
                    cage_velocity_history = np.concatenate([
                        np.zeros_like(cage_model.initial_positions)[None, :, :],
                        cage_velocity_history,
                    ])
                snapshot.update({
                    "cage_diagnostic_times": diagnostic_times,
                    "cage_mooring_tensions": mooring_tensions,
                    "cage_volume": cage_volume,
                    "cage_state_times": diagnostic_times,
                    "cage_position_history": cage_position_history,
                    "cage_velocity_history": cage_velocity_history,
                })
            snapshots.append(snapshot)
            max_eta = float(jnp.max(jnp.abs(state.eta)))
            max_u = float(jnp.max(jnp.abs(state.u)))
            print(
                f"  Step {step:5d} | "
                f"max|eta|={max_eta:.4f} | max|u|={max_u:.4f}"
            )

            if max_eta > 50.0 or jnp.isnan(max_eta):
                print("  DIVERGED - stopping.")
                snapshots.pop()
                diverged = True
                break

        if archive_path is not None:
            completed_saved_steps = snapshots[-1]["step"] if snapshots else 0
            saved_path = save_forward_simulation_archive(
                archive_path,
                snapshots=snapshots,
                params=self.params,
                initial_state=initial_state,
                run_config={
                    "requested_steps": steps,
                    "completed_saved_steps": completed_saved_steps,
                    "save_interval": save_interval,
                    "initial_wave": self.initial_wave,
                    "wave_amplitude": (
                        BreakwaterConfig.WAVE_AMPLITUDE
                        if self.initial_wave
                        else 0.0
                    ),
                    "wave_x0": BreakwaterConfig.WAVE_X0,
                    "move_cage": self.move_cage,
                    "diverged": diverged,
                },
                farm_layout=self.farm_layout,
                cage_dynamics_config=(
                    cage_model.config
                    if cage_model is not None
                    else self.cage_dynamics_config
                ),
            )
            print(f"  Saved run data: {saved_path}")

        return snapshots, self.params


def run_simulation(
    steps=8000,
    save_interval=200,
    farm_layout=None,
    move_cage=True,
    cage_dynamics_config: CageDynamicsConfig | None = None,
    initial_wave=True,
    archive_path=None,
    *,
    params=None,
):
    """Run the forward simulation with default or supplied solver parameters."""
    return ForwardSimulation3D(
        params=params,
        farm_layout=farm_layout,
        move_cage=move_cage,
        cage_dynamics_config=cage_dynamics_config,
        initial_wave=initial_wave,
    ).run(
        steps=steps,
        save_interval=save_interval,
        archive_path=archive_path,
    )
