"""Gradient-based placement optimization for one four-line fish cage.

This component composes the existing water solver and cage dynamics without
adding optimization logic to either model. The design variables are

    1. the cage centre x-coordinate,
    2. the cage centre y-coordinate, and
    3. one rotation angle for the regular four-anchor pattern.

For every candidate design, the cage is first settled in calm water. Three
full-width incident waves are then released sequentially at configurable
headings during one continuous simulation. The four line tensions are evaluated
at every hydrodynamic time step. The optimized objective is a smooth maximum of
the combined line tension over the complete run,

    J = tau log(mean_t exp(sum_i(T_i(t)) / tau)).

As tau approaches zero this approaches max_t sum_i(T_i(t)), while remaining
smooth enough for gradient descent. JAX differentiates through the complete
cage settling and continuous wave-driven structural trajectory. The one-way
water solution does not depend on cage placement, so its gradient is stopped
while its velocity field is still sampled by the differentiable cage model.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from breakwater_config import BreakwaterConfig
from breakwater_setup import create_initial_state, create_params
from directional_wave_3d import initialize_directional_wave, superimpose_wave
from fish_farm import FishFarmLayout, create_default_single_cage_layout
from fish_farm_diagnostics import FishCageDiagnostics
from fish_farm_dynamics import (
    CageDynamicsConfig,
    CageDynamicsState,
    create_single_cage_dynamics,
)
from mooring_optimization_bathymetry import (
    MooringOptimizationBathymetryConfig,
    build_mooring_optimization_bathymetry,
)
from run_data_archive import save_mooring_optimization_archive
from solver_3d import Solver3D


DEFAULT_PLOT = Path("mooring_placement_optimization.png")


@dataclass(frozen=True)
class MooringPlacementOptimizationConfig:
    """Search bounds and numerical controls for the placement problem."""

    x_min: float = 100.0
    x_max: float = 255.0
    y_min: float = 15.0
    y_max: float = 65.0
    wave_x0: float = 35.0
    wave_amplitude: float = BreakwaterConfig.WAVE_AMPLITUDE
    wave_headings_degrees: tuple[float, float, float] = (0.0, 12.0, -12.0)
    wave_spacing_seconds: float = 25.0
    settling_steps: int = 1500
    checkpoint_steps: int = 100
    learning_rate: float = 0.04
    smooth_max_temperature_kn: float = 0.05
    max_anchor_rotation_degrees: float = 45.0
    print_every: int = 1

    def __post_init__(self):
        if self.x_min >= self.x_max:
            raise ValueError("x_min must be less than x_max.")
        if self.y_min >= self.y_max:
            raise ValueError("y_min must be less than y_max.")
        if self.wave_amplitude <= 0.0:
            raise ValueError("wave_amplitude must be positive.")
        if len(self.wave_headings_degrees) != 3:
            raise ValueError("Exactly three wave headings are required.")
        headings = np.asarray(self.wave_headings_degrees, dtype=float)
        if not np.all(np.isfinite(headings)):
            raise ValueError("Wave headings must be finite.")
        if np.count_nonzero(np.isclose(headings, 0.0)) != 1:
            raise ValueError("Wave headings must contain one straight-on case.")
        if not (np.any(headings > 0.0) and np.any(headings < 0.0)):
            raise ValueError("Wave headings must contain both off-angle directions.")
        if self.wave_spacing_seconds <= 0.0:
            raise ValueError("wave_spacing_seconds must be positive.")
        if any(abs(heading) > 30.0 for heading in self.wave_headings_degrees):
            raise ValueError(
                "Wave headings must remain within 30 degrees because the y "
                "boundaries are impermeable walls."
            )
        if self.settling_steps < 0:
            raise ValueError("settling_steps cannot be negative.")
        if self.checkpoint_steps < 1:
            raise ValueError("checkpoint_steps must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.smooth_max_temperature_kn <= 0.0:
            raise ValueError("smooth_max_temperature_kn must be positive.")
        if self.max_anchor_rotation_degrees <= 0.0:
            raise ValueError("max_anchor_rotation_degrees must be positive.")
        if self.print_every < 1:
            raise ValueError("print_every must be positive.")


@dataclass(frozen=True)
class MooringPlacementOptimizationResult:
    """Optimization history and the best design encountered during training."""

    history: dict[str, np.ndarray]
    initial_center_x: float
    initial_center_y: float
    initial_rotation_degrees: float
    best_center_x: float
    best_center_y: float
    best_rotation_degrees: float
    best_loss_kn: float
    best_exact_peak_kn: float
    best_rms_kn: float
    best_anchors: np.ndarray
    best_attachment_xy: np.ndarray
    best_raw_design: np.ndarray
    cage_center_y: float
    cage_radius: float
    bathymetry: np.ndarray
    domain_extent: tuple[float, float, float, float]
    search_bounds: tuple[float, float, float, float]
    simulation_time: np.ndarray
    wave_headings_degrees: np.ndarray
    wave_release_times: np.ndarray


class MooringPlacementOptimizer:
    """Optimize cage position and four-anchor rotation through the full model."""

    def __init__(
        self,
        layout: FishFarmLayout | None = None,
        config: MooringPlacementOptimizationConfig | None = None,
        dynamics_config: CageDynamicsConfig | None = None,
        bathymetry_config: MooringOptimizationBathymetryConfig | None = None,
        params=None,
        solver=None,
    ):
        self.params = params or create_params()
        self.solver = solver or Solver3D(self.params)
        self.layout = layout or create_default_single_cage_layout(self.params)
        self.config = config or MooringPlacementOptimizationConfig()
        self.dynamics_config = dynamics_config or CageDynamicsConfig()
        self.bathymetry_config = (
            bathymetry_config or MooringOptimizationBathymetryConfig()
        )

        if len(self.layout.cages) != 1:
            raise ValueError("Mooring placement optimization requires one cage.")
        if self.dynamics_config.n_moorings != 4:
            raise ValueError("This optimization currently requires exactly four moorings.")

        self.cage = self.layout.cages[0]
        optimization_depth = build_mooring_optimization_bathymetry(
            self.params,
            self.bathymetry_config,
        )
        self.calm_water = create_initial_state(self.params).replace(
            h=optimization_depth
        )
        self.wave_pulses = tuple(
            initialize_directional_wave(
                self.calm_water,
                self.params,
                amplitude=self.config.wave_amplitude,
                x0=self.config.wave_x0,
                heading_degrees=heading,
            )
            for heading in self.config.wave_headings_degrees
        )
        self.wave_water = self.wave_pulses[0]
        self.wave_release_steps = tuple(
            int(round(index * self.config.wave_spacing_seconds / self.params.dt))
            for index in range(len(self.wave_pulses))
        )
        self.cage_model, self.construction_state = create_single_cage_dynamics(
            self.layout,
            self.params,
            self.calm_water.h,
            config=self.dynamics_config,
        )
        if self.cage.bottom_depth >= float(np.min(np.asarray(optimization_depth))):
            raise ValueError(
                "The cage draft must be smaller than the shallowest optimization "
                "bathymetry depth."
            )
        self._validate_search_region()

    def _validate_search_region(self):
        anchor_radius = self.dynamics_config.anchor_radius_factor * self.cage.radius
        domain_x = self.params.nx * self.params.dx
        domain_y = self.params.ny * self.params.dy
        sponge_width = self.params.sponge_cells * self.params.dx
        usable_x_max = domain_x - sponge_width - anchor_radius

        if self.config.x_min - anchor_radius < 0.0:
            raise ValueError("x_min places at least one anchor outside the domain.")
        if self.config.x_max > usable_x_max:
            raise ValueError(
                "x_max places the cage anchors in the outlet sponge or outside "
                f"the domain; use x_max <= {usable_x_max:.1f} m."
            )
        if self.config.y_min - anchor_radius < 0.0:
            raise ValueError("y_min places at least one anchor outside the domain.")
        if self.config.y_max + anchor_radius > domain_y:
            raise ValueError(
                "y_max places at least one anchor outside the domain; use "
                f"y_max <= {domain_y - anchor_radius:.1f} m."
            )
        if not self.config.x_min < self.cage.center_x < self.config.x_max:
            raise ValueError("The initial cage x-coordinate must lie inside the search bounds.")
        if not self.config.y_min < self.cage.center_y < self.config.y_max:
            raise ValueError("The initial cage y-coordinate must lie inside the search bounds.")

    def _decode_design(self, raw_design):
        x_fraction = jax.nn.sigmoid(raw_design[0])
        center_x = self.config.x_min + (
            self.config.x_max - self.config.x_min
        ) * x_fraction
        y_fraction = jax.nn.sigmoid(raw_design[1])
        center_y = self.config.y_min + (
            self.config.y_max - self.config.y_min
        ) * y_fraction
        max_rotation = jnp.deg2rad(self.config.max_anchor_rotation_degrees)
        rotation = max_rotation * jnp.tanh(raw_design[2])
        return center_x, center_y, rotation

    def _initial_raw_design(self):
        x_fraction = (
            (self.cage.center_x - self.config.x_min)
            / (self.config.x_max - self.config.x_min)
        )
        y_fraction = (
            (self.cage.center_y - self.config.y_min)
            / (self.config.y_max - self.config.y_min)
        )
        x_fraction = np.clip(x_fraction, 1e-4, 1.0 - 1e-4)
        y_fraction = np.clip(y_fraction, 1e-4, 1.0 - 1e-4)
        raw_x = np.log(x_fraction / (1.0 - x_fraction))
        raw_y = np.log(y_fraction / (1.0 - y_fraction))
        return jnp.array([raw_x, raw_y, 0.0], dtype=jnp.float32)

    def _sample_bathymetry(self, xy):
        x = jnp.clip(
            xy[:, 0] / self.params.dx - 0.5,
            0.0,
            self.params.nx - 1.0,
        )
        y = jnp.clip(
            xy[:, 1] / self.params.dy - 0.5,
            0.0,
            self.params.ny - 1.0,
        )
        x0 = jnp.floor(x).astype(jnp.int32)
        y0 = jnp.floor(y).astype(jnp.int32)
        x1 = jnp.minimum(x0 + 1, self.params.nx - 1)
        y1 = jnp.minimum(y0 + 1, self.params.ny - 1)
        wx = x - x0
        wy = y - y0
        h = self.calm_water.h
        lower = h[y0, x0] + wx * (h[y0, x1] - h[y0, x0])
        upper = h[y1, x0] + wx * (h[y1, x1] - h[y1, x0])
        return lower + wy * (upper - lower)

    def _build_design(self, raw_design):
        center_x, center_y, rotation = self._decode_design(raw_design)
        centre = jnp.array([center_x, center_y])
        base_angle = (
            2.0
            * jnp.pi
            * jnp.arange(self.dynamics_config.n_moorings)
            / self.dynamics_config.n_moorings
        )
        angle = base_angle + rotation
        anchor_radius = self.dynamics_config.anchor_radius_factor * self.cage.radius
        anchor_xy = centre + anchor_radius * jnp.stack(
            [jnp.cos(angle), jnp.sin(angle)],
            axis=1,
        )
        anchors = jnp.column_stack(
            [anchor_xy, -self._sample_bathymetry(anchor_xy)]
        )

        translation = jnp.array(
            [
                center_x - self.cage.center_x,
                center_y - self.cage.center_y,
                0.0,
            ]
        )
        positions = self.construction_state.positions + translation
        state = CageDynamicsState(
            positions=positions,
            velocities=jnp.zeros_like(positions),
        )
        attachment = positions[self.cage_model.mooring_node_ids]
        line_lengths = jnp.linalg.norm(anchors - attachment, axis=1)
        rest_lengths = self.dynamics_config.mooring_rest_fraction * line_lengths
        return center_x, center_y, rotation, anchors, rest_lengths, state

    def _settle_cage(self, state, anchors, rest_lengths):
        def settle_step(cage, _):
            cage = self.cage_model.step_with_moorings(
                cage,
                self.calm_water,
                anchors,
                rest_lengths,
            )
            return cage, None

        if self.config.settling_steps:
            state, _ = jax.lax.scan(
                jax.checkpoint(settle_step),
                state,
                None,
                length=self.config.settling_steps,
            )
        return state.replace(velocities=jnp.zeros_like(state.velocities))

    def _inject_scheduled_waves(self, water, step_index):
        """Inject later pulses without resetting the continuous water state."""
        for pulse, release_step in zip(
            self.wave_pulses[1:],
            self.wave_release_steps[1:],
        ):
            water = jax.lax.cond(
                step_index == release_step,
                lambda current, pulse=pulse: superimpose_wave(current, pulse),
                lambda current: current,
                water,
            )
        return water

    def _make_objective(self, steps):
        if steps <= 0:
            raise ValueError("steps must be positive.")

        model = self.cage_model
        solver = self.solver
        temperature = self.config.smooth_max_temperature_kn
        chunk_steps = self.config.checkpoint_steps
        full_chunks, remainder = divmod(steps, chunk_steps)

        def add_tension_statistics(carry, tensions):
            (
                water,
                cage,
                step_index,
                log_sum_exp,
                exact_peak,
                square_sum,
                line_peak,
            ) = carry
            total_kn = jnp.sum(tensions) / 1000.0
            return (
                water,
                cage,
                step_index,
                jnp.logaddexp(log_sum_exp, total_kn / temperature),
                jnp.maximum(exact_peak, total_kn),
                square_sum + total_kn**2,
                jnp.maximum(line_peak, tensions / 1000.0),
            )

        def objective(raw_design):
            (
                center_x,
                center_y,
                rotation,
                anchors,
                rest_lengths,
                cage,
            ) = self._build_design(raw_design)
            cage = self._settle_cage(cage, anchors, rest_lengths)
            attachment_xy = cage.positions[model.mooring_node_ids, :2]
            initial_tensions = model.mooring_tensions(
                cage.positions,
                anchors=anchors,
                mooring_rest_lengths=rest_lengths,
            )
            initial_total_kn = jnp.sum(initial_tensions) / 1000.0
            tension_segments = [initial_tensions[None, :] / 1000.0]
            carry = (
                self.wave_water,
                cage,
                jnp.asarray(0, dtype=jnp.int32),
                initial_total_kn / temperature,
                initial_total_kn,
                initial_total_kn**2,
                initial_tensions / 1000.0,
            )

            def simulation_step(carry, _):
                water, cage, step_index, _, _, _, _ = carry
                water = self._inject_scheduled_waves(water, step_index)
                # The coupling is currently one-way. Water is therefore
                # independent of the design and needs no reverse-mode graph.
                water = jax.lax.stop_gradient(solver.step(water))
                cage = model.step_with_moorings(
                    cage,
                    water,
                    anchors,
                    rest_lengths,
                )
                tensions = model.mooring_tensions(
                    cage.positions,
                    anchors=anchors,
                    mooring_rest_lengths=rest_lengths,
                )
                carry = (
                    water,
                    cage,
                    step_index + 1,
                    carry[3],
                    carry[4],
                    carry[5],
                    carry[6],
                )
                return add_tension_statistics(carry, tensions), tensions / 1000.0

            def simulation_chunk(carry, _):
                carry, tension_history = jax.lax.scan(
                    simulation_step,
                    carry,
                    None,
                    length=chunk_steps,
                )
                return carry, tension_history

            if full_chunks:
                carry, chunk_tensions = jax.lax.scan(
                    jax.checkpoint(simulation_chunk),
                    carry,
                    None,
                    length=full_chunks,
                )
                tension_segments.append(
                    chunk_tensions.reshape((-1, chunk_tensions.shape[-1]))
                )
            if remainder:
                carry, remainder_tensions = jax.lax.scan(
                    jax.checkpoint(simulation_step),
                    carry,
                    None,
                    length=remainder,
                )
                tension_segments.append(remainder_tensions)

            _, _, _, log_sum_exp, exact_peak, square_sum, line_peak = carry
            sample_count = steps + 1
            smooth_peak = temperature * (
                log_sum_exp - jnp.log(jnp.asarray(sample_count))
            )
            rms_total = jnp.sqrt(square_sum / sample_count)
            tension_history = jnp.concatenate(tension_segments, axis=0)
            return smooth_peak, (
                center_x,
                center_y,
                rotation,
                exact_peak,
                rms_total,
                line_peak,
                anchors,
                attachment_xy,
                tension_history,
            )

        return objective

    def _run_forward_comparison(
        self,
        initial_raw_design,
        best_raw_design,
        steps,
        save_interval,
    ):
        """Replay both designs through the same continuous three-wave run."""
        if save_interval <= 0:
            raise ValueError("archive_save_interval must be positive.")

        model = self.cage_model
        solver = self.solver
        diagnostics = FishCageDiagnostics(model)

        def prepare_design(raw_design):
            raw_design = jnp.asarray(raw_design)
            (
                center_x,
                center_y,
                rotation,
                anchors,
                rest_lengths,
                cage,
            ) = self._build_design(raw_design)
            cage = self._settle_cage(cage, anchors, rest_lengths)
            return {
                "raw_design": raw_design,
                "center_x": center_x,
                "center_y": center_y,
                "rotation_degrees": jnp.rad2deg(rotation),
                "anchors": anchors,
                "mooring_rest_lengths": rest_lengths,
                "cage": cage,
            }

        initial = prepare_design(initial_raw_design)
        optimized = prepare_design(best_raw_design)
        water = self.wave_water

        @partial(jax.jit, static_argnums=(8,))
        def advance_chunk(
            water_state,
            initial_cage,
            optimized_cage,
            initial_anchors,
            initial_rest_lengths,
            optimized_anchors,
            optimized_rest_lengths,
            start_step,
            n_steps,
        ):
            def body(carry, _):
                water_step, initial_step, optimized_step, step_index = carry
                water_step = self._inject_scheduled_waves(
                    water_step,
                    step_index,
                )
                water_step = solver.step(water_step)
                initial_step = model.step_with_moorings(
                    initial_step,
                    water_step,
                    initial_anchors,
                    initial_rest_lengths,
                )
                optimized_step = model.step_with_moorings(
                    optimized_step,
                    water_step,
                    optimized_anchors,
                    optimized_rest_lengths,
                )
                initial_tensions = model.mooring_tensions(
                    initial_step.positions,
                    anchors=initial_anchors,
                    mooring_rest_lengths=initial_rest_lengths,
                )
                optimized_tensions = model.mooring_tensions(
                    optimized_step.positions,
                    anchors=optimized_anchors,
                    mooring_rest_lengths=optimized_rest_lengths,
                )
                output = (
                    initial_step.positions,
                    initial_step.velocities,
                    initial_tensions,
                    diagnostics.enclosed_volume(initial_step.positions),
                    optimized_step.positions,
                    optimized_step.velocities,
                    optimized_tensions,
                    diagnostics.enclosed_volume(optimized_step.positions),
                )
                return (
                    water_step,
                    initial_step,
                    optimized_step,
                    step_index + 1,
                ), output

            return jax.lax.scan(
                body,
                (
                    water_state,
                    initial_cage,
                    optimized_cage,
                    jnp.asarray(start_step, dtype=jnp.int32),
                ),
                None,
                length=n_steps,
            )

        def initial_history(design):
            cage = design["cage"]
            tensions = model.mooring_tensions(
                cage.positions,
                anchors=design["anchors"],
                mooring_rest_lengths=design["mooring_rest_lengths"],
            )
            return {
                "positions": [np.asarray(cage.positions)[None, :, :]],
                "velocities": [np.asarray(cage.velocities)[None, :, :]],
                "mooring_tensions": [np.asarray(tensions)[None, :]],
                "cage_volume": [
                    np.asarray(diagnostics.enclosed_volume(cage.positions))[None]
                ],
            }

        def water_snapshot(state, step):
            return {
                "step": step,
                "time": step * self.params.dt,
                "eta": np.asarray(state.eta),
                "u_all": np.asarray(state.u),
                "v_all": np.asarray(state.v),
                "omega": np.asarray(state.omega),
            }

        initial_history_data = initial_history(initial)
        optimized_history_data = initial_history(optimized)
        water_snapshots = [water_snapshot(water, 0)]
        completed_steps = 0
        chunk_sizes = [save_interval] * (steps // save_interval)
        if steps % save_interval:
            chunk_sizes.append(steps % save_interval)

        print(
            "  Recording initial/best continuous three-wave comparison: "
            f"{steps} steps, water fields every {save_interval} steps",
            flush=True,
        )
        for chunk_size in chunk_sizes:
            (
                (water, initial["cage"], optimized["cage"], _),
                chunk_history,
            ) = advance_chunk(
                water,
                initial["cage"],
                optimized["cage"],
                initial["anchors"],
                initial["mooring_rest_lengths"],
                optimized["anchors"],
                optimized["mooring_rest_lengths"],
                completed_steps,
                chunk_size,
            )
            (
                initial_positions,
                initial_velocities,
                initial_tensions,
                initial_volume,
                optimized_positions,
                optimized_velocities,
                optimized_tensions,
                optimized_volume,
            ) = chunk_history
            initial_history_data["positions"].append(np.asarray(initial_positions))
            initial_history_data["velocities"].append(np.asarray(initial_velocities))
            initial_history_data["mooring_tensions"].append(
                np.asarray(initial_tensions)
            )
            initial_history_data["cage_volume"].append(np.asarray(initial_volume))
            optimized_history_data["positions"].append(
                np.asarray(optimized_positions)
            )
            optimized_history_data["velocities"].append(
                np.asarray(optimized_velocities)
            )
            optimized_history_data["mooring_tensions"].append(
                np.asarray(optimized_tensions)
            )
            optimized_history_data["cage_volume"].append(
                np.asarray(optimized_volume)
            )
            completed_steps += chunk_size
            water_snapshots.append(water_snapshot(water, completed_steps))
            print(f"    Replay step {completed_steps:5d}/{steps}", flush=True)

        def finalize_design(design, history):
            return {
                "raw_design": np.asarray(design["raw_design"]),
                "center_x": float(design["center_x"]),
                "center_y": float(design["center_y"]),
                "rotation_degrees": float(design["rotation_degrees"]),
                "anchors": np.asarray(design["anchors"]),
                "mooring_rest_lengths": np.asarray(
                    design["mooring_rest_lengths"]
                ),
                "time": np.arange(steps + 1) * self.params.dt,
                **{
                    key: np.concatenate(value, axis=0)
                    for key, value in history.items()
                },
            }

        topology = model.topology
        return {
            "coupling": "one-way; both cage designs share the same water trajectory",
            "water_save_interval": save_interval,
            "wave_amplitude": self.config.wave_amplitude,
            "wave_x0": self.config.wave_x0,
            "wave_headings_degrees": np.asarray(
                self.config.wave_headings_degrees,
                dtype=float,
            ),
            "wave_release_steps": np.asarray(self.wave_release_steps),
            "wave_release_times": (
                np.asarray(self.wave_release_steps) * self.params.dt
            ),
            "wave_spacing_seconds": self.config.wave_spacing_seconds,
            "bathymetry": np.asarray(self.calm_water.h),
            "farm_layout": {"cages": self.layout.cages},
            "water_snapshots": water_snapshots,
            "cage_topology": {
                "triangles": topology.triangles,
                "edges": topology.edges,
                "ring_node_ids": topology.ring_node_ids,
                "top_node_ids": topology.top_node_ids,
                "sinker_node_ids": topology.sinker_node_ids,
                "mooring_node_ids": topology.mooring_node_ids,
                "construction_positions": np.asarray(
                    self.construction_state.positions
                ),
            },
            "initial_design": finalize_design(initial, initial_history_data),
            "optimized_design": finalize_design(
                optimized,
                optimized_history_data,
            ),
        }

    def run(
        self,
        steps: int = 4000,
        epochs: int = 40,
        archive_path=None,
        archive_save_interval: int = 200,
    ):
        """Run gradient descent and return the history plus the best design."""
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if steps <= self.wave_release_steps[-1]:
            final_release_time = self.wave_release_steps[-1] * self.params.dt
            raise ValueError(
                "steps must extend beyond the third wave release at "
                f"{final_release_time:.2f} s (step "
                f"{self.wave_release_steps[-1]})."
            )

        objective = self._make_objective(steps)
        schedule = optax.cosine_decay_schedule(
            init_value=self.config.learning_rate,
            decay_steps=epochs,
            alpha=0.1,
        )
        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(schedule),
        )

        @jax.jit
        def train_step(raw_design, optimizer_state):
            (loss, aux), gradient = jax.value_and_grad(
                objective,
                has_aux=True,
            )(raw_design)
            gradient_is_finite = jnp.all(jnp.isfinite(gradient))
            safe_gradient = jnp.where(gradient_is_finite, gradient, 0.0)
            updates, optimizer_state = optimizer.update(
                safe_gradient,
                optimizer_state,
                raw_design,
            )
            next_design = optax.apply_updates(raw_design, updates)
            gradient_norm = optax.global_norm(safe_gradient)
            return (
                next_design,
                optimizer_state,
                loss,
                aux,
                gradient,
                gradient_norm,
                gradient_is_finite,
            )

        raw_design = self._initial_raw_design()
        initial_raw_design = np.asarray(raw_design)
        optimizer_state = optimizer.init(raw_design)
        history = {
            "loss_kn": [],
            "exact_peak_kn": [],
            "rms_kn": [],
            "center_x": [],
            "center_y": [],
            "rotation_degrees": [],
            "gradient_norm": [],
            "gradient": [],
            "raw_design": [],
            "learning_rate": [],
            "line_peak_kn": [],
            "anchors": [],
            "attachment_xy": [],
            "tension_history_kn": [],
        }
        best = None

        print("--- Mooring Placement Optimization ---")
        print(
            f"  Cage x range: {self.config.x_min:.1f} to "
            f"{self.config.x_max:.1f} m | Cage y range: "
            f"{self.config.y_min:.1f} to {self.config.y_max:.1f} m | "
            f"Steps: {steps} | Epochs: {epochs}"
        )
        print(
            "  Objective: smooth max of combined line tension over one "
            "continuous three-wave run"
        )
        print(
            "  Wave sequence: "
            + ", ".join(
                f"{heading:+.1f} deg at {release * self.params.dt:.1f} s"
                for heading, release in zip(
                    self.config.wave_headings_degrees,
                    self.wave_release_steps,
                )
            )
        )

        for epoch in range(epochs):
            candidate_raw = raw_design
            (
                raw_design,
                optimizer_state,
                loss,
                aux,
                gradient,
                gradient_norm,
                gradient_is_finite,
            ) = train_step(raw_design, optimizer_state)
            if not bool(gradient_is_finite):
                raise FloatingPointError(
                    "The mooring-placement gradient is non-finite at "
                    f"epoch {epoch}: {np.asarray(gradient)}"
                )
            (
                center_x,
                center_y,
                rotation,
                exact_peak,
                rms_total,
                line_peak,
                anchors,
                attachment_xy,
                tension_history,
            ) = aux

            values = {
                "loss_kn": float(loss),
                "exact_peak_kn": float(exact_peak),
                "rms_kn": float(rms_total),
                "center_x": float(center_x),
                "center_y": float(center_y),
                "rotation_degrees": float(jnp.rad2deg(rotation)),
                "gradient_norm": float(gradient_norm),
                "gradient": np.asarray(gradient),
                "raw_design": np.asarray(candidate_raw),
                "learning_rate": float(schedule(epoch)),
                "line_peak_kn": np.asarray(line_peak),
                "anchors": np.asarray(anchors),
                "attachment_xy": np.asarray(attachment_xy),
                "tension_history_kn": np.asarray(tension_history),
            }
            for key in history:
                history[key].append(values[key])

            if best is None or values["loss_kn"] < best["loss_kn"]:
                best = {
                    **values,
                }

            if epoch % self.config.print_every == 0 or epoch == epochs - 1:
                print(
                    f"  Epoch {epoch:03d} | loss={values['loss_kn']:.4f} kN | "
                    f"exact peak={values['exact_peak_kn']:.4f} kN | "
                    f"x={values['center_x']:.2f} m | "
                    f"y={values['center_y']:.2f} m | "
                    f"anchor rotation={values['rotation_degrees']:.2f} deg | "
                    f"|grad|={values['gradient_norm']:.3e}",
                    flush=True,
                )

        history = {
            key: np.asarray(value)
            for key, value in history.items()
        }
        print(
            "  Best design: "
            f"x={best['center_x']:.2f} m, "
            f"y={best['center_y']:.2f} m, "
            f"rotation={best['rotation_degrees']:.2f} deg, "
            f"peak combined tension={best['exact_peak_kn']:.4f} kN"
        )
        result = MooringPlacementOptimizationResult(
            history=history,
            initial_center_x=float(history["center_x"][0]),
            initial_center_y=float(history["center_y"][0]),
            initial_rotation_degrees=float(history["rotation_degrees"][0]),
            best_center_x=best["center_x"],
            best_center_y=best["center_y"],
            best_rotation_degrees=best["rotation_degrees"],
            best_loss_kn=best["loss_kn"],
            best_exact_peak_kn=best["exact_peak_kn"],
            best_rms_kn=best["rms_kn"],
            best_anchors=best["anchors"],
            best_attachment_xy=best["attachment_xy"],
            best_raw_design=best["raw_design"],
            cage_center_y=best["center_y"],
            cage_radius=self.cage.radius,
            bathymetry=np.asarray(self.calm_water.h),
            domain_extent=(
                0.0,
                self.params.nx * self.params.dx,
                0.0,
                self.params.ny * self.params.dy,
            ),
            search_bounds=(
                self.config.x_min,
                self.config.x_max,
                self.config.y_min,
                self.config.y_max,
            ),
            simulation_time=np.arange(steps + 1) * self.params.dt,
            wave_headings_degrees=np.asarray(
                self.config.wave_headings_degrees,
                dtype=float,
            ),
            wave_release_times=(
                np.asarray(self.wave_release_steps) * self.params.dt
            ),
        )
        if archive_path is not None:
            forward_comparison = self._run_forward_comparison(
                initial_raw_design,
                result.best_raw_design,
                steps,
                archive_save_interval,
            )
            saved_path = save_mooring_optimization_archive(
                archive_path,
                result=result,
                params=self.params,
                optimization_config=self.config,
                dynamics_config=self.dynamics_config,
                bathymetry_config=self.bathymetry_config,
                run_config={
                    "steps_per_epoch": steps,
                    "epochs": epochs,
                    "optimizer": "Optax Adam with cosine decay",
                    "objective": (
                        "smooth maximum combined mooring tension over one "
                        "continuous three-wave run"
                    ),
                    "wave_x0": self.config.wave_x0,
                    "wave_amplitude": self.config.wave_amplitude,
                    "wave_headings_degrees": self.config.wave_headings_degrees,
                    "wave_release_steps": self.wave_release_steps,
                    "wave_release_times": tuple(
                        step * self.params.dt
                        for step in self.wave_release_steps
                    ),
                    "wave_spacing_seconds": self.config.wave_spacing_seconds,
                    "tension_history_axes": (
                        "epoch",
                        "time",
                        "line",
                    ),
                    "archive_save_interval": archive_save_interval,
                },
                forward_comparison=forward_comparison,
            )
            archive_size_mib = Path(saved_path).stat().st_size / (1024.0**2)
            print(
                f"  Saved optimization and forward comparison data: {saved_path} "
                f"({archive_size_mib:.1f} MiB)"
            )
        return result


def plot_mooring_placement_optimization(
    result: MooringPlacementOptimizationResult,
    path: str | Path = DEFAULT_PLOT,
    show: bool = True,
):
    """Plot convergence, the 2D search path, and the optimized anchor plan."""
    history = result.history
    epochs = np.arange(history["loss_kn"].shape[0])
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))

    axes[0, 0].plot(epochs, history["loss_kn"], label="Smooth peak loss")
    axes[0, 0].plot(
        epochs,
        history["exact_peak_kn"],
        linestyle="--",
        label="Exact peak combined tension",
    )
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Combined tension (kN)")
    axes[0, 0].set_title("Training objective")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, history["center_x"])
    axes[0, 1].axhline(result.best_center_x, color="black", linestyle="--")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Cage centre x (m)")
    axes[0, 1].set_title("Longitudinal placement")
    axes[0, 1].grid(alpha=0.3)

    axes[0, 2].plot(epochs, history["center_y"])
    axes[0, 2].axhline(result.best_center_y, color="black", linestyle="--")
    axes[0, 2].set_xlabel("Epoch")
    axes[0, 2].set_ylabel("Cage centre y (m)")
    axes[0, 2].set_title("Lateral placement")
    axes[0, 2].grid(alpha=0.3)

    axes[1, 0].plot(epochs, history["rotation_degrees"])
    axes[1, 0].axhline(result.best_rotation_degrees, color="black", linestyle="--")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Anchor rotation (degrees)")
    axes[1, 0].set_title("Anchor-pattern rotation")
    axes[1, 0].grid(alpha=0.3)

    terrain = axes[1, 1]
    terrain_image = terrain.imshow(
        result.bathymetry,
        origin="lower",
        extent=result.domain_extent,
        aspect="auto",
        cmap="viridis_r",
    )
    terrain.plot(
        history["center_x"],
        history["center_y"],
        color="white",
        linewidth=1.5,
        marker=".",
        markersize=4,
        label="Optimization path",
    )
    terrain.scatter(
        history["center_x"][0],
        history["center_y"][0],
        color="tab:orange",
        marker="o",
        label="Initial",
    )
    terrain.scatter(
        result.best_center_x,
        result.best_center_y,
        color="red",
        marker="*",
        s=90,
        label="Best",
    )
    x_min, x_max, y_min, y_max = result.search_bounds
    terrain.add_patch(
        plt.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            fill=False,
            color="white",
            linestyle="--",
            linewidth=1.0,
            label="Search region",
        )
    )
    terrain.set_xlabel("x (m)")
    terrain.set_ylabel("y (m)")
    terrain.set_title("Placement path over seabed")
    terrain.legend(fontsize=8)
    colorbar = fig.colorbar(terrain_image, ax=terrain, fraction=0.046, pad=0.04)
    colorbar.set_label("Depth (m)")

    plan = axes[1, 2]
    plan.imshow(
        result.bathymetry,
        origin="lower",
        extent=result.domain_extent,
        aspect="auto",
        cmap="viridis_r",
        alpha=0.75,
    )
    cage_circle = plt.Circle(
        (result.best_center_x, result.best_center_y),
        result.cage_radius,
        fill=False,
        linewidth=2.0,
        color="tab:blue",
        label="Cage collar",
    )
    plan.add_patch(cage_circle)
    for index, (anchor, attachment) in enumerate(
        zip(result.best_anchors, result.best_attachment_xy)
    ):
        plan.plot(
            [attachment[0], anchor[0]],
            [attachment[1], anchor[1]],
            color="0.35",
        )
        plan.scatter(anchor[0], anchor[1], marker="x", color="black")
        plan.text(anchor[0], anchor[1], f" M{index + 1}")
    plan.set_aspect("equal", adjustable="box")
    plan_radius = max(
        np.ptp(result.best_anchors[:, 0]),
        np.ptp(result.best_anchors[:, 1]),
    )
    plan_margin = max(5.0, 0.35 * plan_radius)
    plan.set_xlim(
        result.best_anchors[:, 0].min() - plan_margin,
        result.best_anchors[:, 0].max() + plan_margin,
    )
    plan.set_ylim(
        result.best_anchors[:, 1].min() - plan_margin,
        result.best_anchors[:, 1].max() + plan_margin,
    )
    plan.set_xlabel("x (m)")
    plan.set_ylabel("y (m)")
    plan.set_title("Best four-anchor plan")
    plan.grid(alpha=0.3)
    plan.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    if show:
        plt.show(block=True)
    plt.close(fig)
    return fig


def run_mooring_placement_optimization(
    steps: int = 4000,
    epochs: int = 40,
    layout: FishFarmLayout | None = None,
    config: MooringPlacementOptimizationConfig | None = None,
    dynamics_config: CageDynamicsConfig | None = None,
    bathymetry_config: MooringOptimizationBathymetryConfig | None = None,
    params=None,
    archive_path=None,
    archive_save_interval: int = 200,
):
    """Convenience entry point using the reference cage when layout is omitted."""
    optimizer = MooringPlacementOptimizer(
        layout=layout,
        config=config,
        dynamics_config=dynamics_config,
        bathymetry_config=bathymetry_config,
        params=params,
    )
    result = optimizer.run(
        steps=steps,
        epochs=epochs,
        archive_path=archive_path,
        archive_save_interval=archive_save_interval,
    )
    plot_mooring_placement_optimization(result)
    return result
