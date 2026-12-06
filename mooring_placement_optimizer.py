"""Three-start placement optimization for one four-line fish-cage design.

This component composes the existing water solver and cage dynamics without
adding optimization logic to either model. The design variables are

    1. the cage centre x-coordinate,
    2. the cage centre y-coordinate, and
    3. one rotation angle for the regular four-anchor pattern.

Three independent placement candidates are first settled in calm water. Three
full-width incident waves are then released sequentially during one continuous
simulation. The water state is advanced once per time step and shared by all
three candidates; only the cage dynamics are batched. The four line tensions
are evaluated at every hydrodynamic time step. Each candidate minimizes a
smooth maximum of its combined line tension over the complete run,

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
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import optax
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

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

    x_min: float = 65.0
    x_max: float = 258.0
    y_min: float = 13.0
    y_max: float = 67.0
    wave_x0: float = 20.0
    wave_amplitude: float = BreakwaterConfig.WAVE_AMPLITUDE
    wave_headings_degrees: tuple[float, float, float] = (0.0, 12.0, -12.0)
    wave_spacing_seconds: float = 25.0
    settling_steps: int = 1500
    checkpoint_steps: int = 100
    learning_rate: float = 0.04
    smooth_max_temperature_kn: float = 0.05
    max_anchor_rotation_degrees: float = 45.0
    initial_designs: tuple[tuple[float, float, float], ...] | None = None
    print_every: int = 1
    minimum_epochs: int = 15
    convergence_patience: int = 8
    convergence_relative_tolerance: float = 1.0e-4
    convergence_absolute_tolerance: float = 1.0e-5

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
        if self.initial_designs is not None:
            designs = np.asarray(self.initial_designs, dtype=float)
            if designs.shape != (3, 3) or not np.all(np.isfinite(designs)):
                raise ValueError(
                    "initial_designs must contain exactly three finite "
                    "(x, y, rotation_degrees) entries."
                )
        if self.print_every < 1:
            raise ValueError("print_every must be positive.")
        if self.minimum_epochs < 1:
            raise ValueError("minimum_epochs must be positive.")
        if self.convergence_patience < 1:
            raise ValueError("convergence_patience must be positive.")
        if self.convergence_relative_tolerance < 0.0:
            raise ValueError("convergence_relative_tolerance cannot be negative.")
        if self.convergence_absolute_tolerance < 0.0:
            raise ValueError("convergence_absolute_tolerance cannot be negative.")
        if (
            self.convergence_relative_tolerance == 0.0
            and self.convergence_absolute_tolerance == 0.0
        ):
            raise ValueError("At least one convergence tolerance must be positive.")


@dataclass(frozen=True)
class MooringPlacementOptimizationResult:
    """Histories and independently best designs for the three starting points."""

    history: dict[str, np.ndarray]
    initial_center_x: np.ndarray
    initial_center_y: np.ndarray
    initial_rotation_degrees: np.ndarray
    best_center_x: np.ndarray
    best_center_y: np.ndarray
    best_rotation_degrees: np.ndarray
    best_loss_kn: np.ndarray
    best_exact_peak_kn: np.ndarray
    best_rms_kn: np.ndarray
    best_anchors: np.ndarray
    best_attachment_xy: np.ndarray
    best_raw_design: np.ndarray
    cage_radius: float
    bathymetry: np.ndarray
    domain_extent: tuple[float, float, float, float]
    search_bounds: tuple[float, float, float, float]
    simulation_time: np.ndarray
    wave_headings_degrees: np.ndarray
    wave_release_times: np.ndarray
    epochs_completed: int
    converged: bool


class MooringPlacementOptimizer:
    """Optimize three cage placements through one shared water simulation."""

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

        if not 0.0 < self.config.wave_x0 < self.config.x_min:
            raise ValueError(
                "wave_x0 must be inside the domain and upstream of the search region."
            )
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
        initial_designs = self._initial_design_values()
        if np.any(initial_designs[:, 0] <= self.config.x_min) or np.any(
            initial_designs[:, 0] >= self.config.x_max
        ):
            raise ValueError("Every initial cage x-coordinate must lie inside the bounds.")
        if np.any(initial_designs[:, 1] <= self.config.y_min) or np.any(
            initial_designs[:, 1] >= self.config.y_max
        ):
            raise ValueError("Every initial cage y-coordinate must lie inside the bounds.")
        if np.any(
            np.abs(initial_designs[:, 2])
            >= self.config.max_anchor_rotation_degrees
        ):
            raise ValueError(
                "Every initial rotation must lie strictly inside the rotation bounds."
            )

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

    def _initial_design_values(self):
        if self.config.initial_designs is not None:
            return np.asarray(self.config.initial_designs, dtype=float)

        x_span = self.config.x_max - self.config.x_min
        y_span = self.config.y_max - self.config.y_min
        rotation = 0.65 * self.config.max_anchor_rotation_degrees
        return np.asarray(
            (
                (
                    self.config.x_min + 0.15 * x_span,
                    self.config.y_min + 0.20 * y_span,
                    -rotation,
                ),
                (
                    self.cage.center_x,
                    self.cage.center_y,
                    0.0,
                ),
                (
                    self.config.x_min + 0.85 * x_span,
                    self.config.y_min + 0.80 * y_span,
                    rotation,
                ),
            ),
            dtype=float,
        )

    def _encode_design(self, design):
        center_x, center_y, rotation_degrees = design
        x_fraction = (
            (center_x - self.config.x_min)
            / (self.config.x_max - self.config.x_min)
        )
        y_fraction = (
            (center_y - self.config.y_min)
            / (self.config.y_max - self.config.y_min)
        )
        x_fraction = np.clip(x_fraction, 1e-4, 1.0 - 1e-4)
        y_fraction = np.clip(y_fraction, 1e-4, 1.0 - 1e-4)
        raw_x = np.log(x_fraction / (1.0 - x_fraction))
        raw_y = np.log(y_fraction / (1.0 - y_fraction))
        rotation_fraction = np.clip(
            rotation_degrees / self.config.max_anchor_rotation_degrees,
            -1.0 + 1e-4,
            1.0 - 1e-4,
        )
        raw_rotation = np.arctanh(rotation_fraction)
        return np.asarray([raw_x, raw_y, raw_rotation], dtype=np.float32)

    def _initial_raw_designs(self):
        return jnp.asarray(
            np.stack(
                [self._encode_design(design) for design in self._initial_design_values()]
            )
        )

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

    def _build_designs(self, raw_designs):
        return jax.vmap(self._build_design)(raw_designs)

    def _settle_cages(self, states, anchors, rest_lengths):
        return jax.vmap(self._settle_cage)(states, anchors, rest_lengths)

    def _step_cages(self, cages, water, anchors, rest_lengths):
        return jax.vmap(
            self.cage_model.step_with_moorings,
            in_axes=(0, None, 0, 0),
        )(cages, water, anchors, rest_lengths)

    def _cage_tensions(self, cages, anchors, rest_lengths):
        return jax.vmap(
            self.cage_model.mooring_tensions,
            in_axes=(0, 0, 0),
        )(cages.positions, anchors, rest_lengths)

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
            total_kn = jnp.sum(tensions, axis=1) / 1000.0
            return (
                water,
                cage,
                step_index,
                jnp.logaddexp(log_sum_exp, total_kn / temperature),
                jnp.maximum(exact_peak, total_kn),
                square_sum + total_kn**2,
                jnp.maximum(line_peak, tensions / 1000.0),
            )

        def objective(raw_designs):
            (
                center_x,
                center_y,
                rotation,
                anchors,
                rest_lengths,
                cages,
            ) = self._build_designs(raw_designs)
            cages = self._settle_cages(cages, anchors, rest_lengths)
            attachment_xy = cages.positions[:, model.mooring_node_ids, :2]
            initial_tensions = self._cage_tensions(
                cages,
                anchors,
                rest_lengths,
            )
            initial_total_kn = jnp.sum(initial_tensions, axis=1) / 1000.0
            tension_segments = [initial_tensions[None, :, :] / 1000.0]
            carry = (
                self.wave_water,
                cages,
                jnp.asarray(0, dtype=jnp.int32),
                initial_total_kn / temperature,
                initial_total_kn,
                initial_total_kn**2,
                initial_tensions / 1000.0,
            )

            def simulation_step(carry, _):
                water, cages, step_index, _, _, _, _ = carry
                water = self._inject_scheduled_waves(water, step_index)
                # The coupling is currently one-way. Water is therefore
                # independent of all designs and is advanced only once.
                water = jax.lax.stop_gradient(solver.step(water))
                cages = self._step_cages(
                    cages,
                    water,
                    anchors,
                    rest_lengths,
                )
                tensions = self._cage_tensions(
                    cages,
                    anchors,
                    rest_lengths,
                )
                carry = (
                    water,
                    cages,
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
                    chunk_tensions.reshape((-1,) + chunk_tensions.shape[-2:])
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
            tension_history = jnp.swapaxes(
                jnp.concatenate(tension_segments, axis=0),
                0,
                1,
            )
            # The sum supplies one scalar to JAX while retaining three
            # independent gradients because the candidate dynamics do not mix.
            return jnp.sum(smooth_peak), (
                smooth_peak,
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
        initial_raw_designs,
        best_raw_designs,
        steps,
        save_interval,
    ):
        """Replay all initial and optimized starts through one water trajectory."""
        if save_interval <= 0:
            raise ValueError("archive_save_interval must be positive.")

        model = self.cage_model
        solver = self.solver
        diagnostics = FishCageDiagnostics(model)

        def prepare_designs(raw_designs):
            raw_designs = jnp.asarray(raw_designs)
            (
                center_x,
                center_y,
                rotation,
                anchors,
                rest_lengths,
                cages,
            ) = self._build_designs(raw_designs)
            cages = self._settle_cages(cages, anchors, rest_lengths)
            return {
                "raw_design": raw_designs,
                "center_x": center_x,
                "center_y": center_y,
                "rotation_degrees": jnp.rad2deg(rotation),
                "anchors": anchors,
                "mooring_rest_lengths": rest_lengths,
                "cages": cages,
            }

        initial = prepare_designs(initial_raw_designs)
        optimized = prepare_designs(best_raw_designs)
        water = self.wave_water

        @partial(jax.jit, static_argnums=(8,))
        def advance_chunk(
            water_state,
            initial_cages,
            optimized_cages,
            initial_anchors,
            initial_rest_lengths,
            optimized_anchors,
            optimized_rest_lengths,
            start_step,
            n_steps,
        ):
            def body(carry, _):
                water_step, initial_steps, optimized_steps, step_index = carry
                water_step = self._inject_scheduled_waves(
                    water_step,
                    step_index,
                )
                water_step = solver.step(water_step)
                initial_steps = self._step_cages(
                    initial_steps,
                    water_step,
                    initial_anchors,
                    initial_rest_lengths,
                )
                optimized_steps = self._step_cages(
                    optimized_steps,
                    water_step,
                    optimized_anchors,
                    optimized_rest_lengths,
                )
                initial_tensions = self._cage_tensions(
                    initial_steps,
                    initial_anchors,
                    initial_rest_lengths,
                )
                optimized_tensions = self._cage_tensions(
                    optimized_steps,
                    optimized_anchors,
                    optimized_rest_lengths,
                )
                output = (
                    initial_steps.positions,
                    initial_steps.velocities,
                    initial_tensions,
                    jax.vmap(diagnostics.enclosed_volume)(initial_steps.positions),
                    optimized_steps.positions,
                    optimized_steps.velocities,
                    optimized_tensions,
                    jax.vmap(diagnostics.enclosed_volume)(optimized_steps.positions),
                )
                return (
                    water_step,
                    initial_steps,
                    optimized_steps,
                    step_index + 1,
                ), output

            return jax.lax.scan(
                body,
                (
                    water_state,
                    initial_cages,
                    optimized_cages,
                    jnp.asarray(start_step, dtype=jnp.int32),
                ),
                None,
                length=n_steps,
            )

        def initial_history(design):
            cages = design["cages"]
            tensions = self._cage_tensions(
                cages,
                design["anchors"],
                design["mooring_rest_lengths"],
            )
            return {
                "positions": [np.asarray(cages.positions)[None, ...]],
                "velocities": [np.asarray(cages.velocities)[None, ...]],
                "mooring_tensions": [np.asarray(tensions)[None, ...]],
                "cage_volume": [
                    np.asarray(
                        jax.vmap(diagnostics.enclosed_volume)(cages.positions)
                    )[None, ...]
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
            "  Recording three initial/best continuous-wave comparisons: "
            f"{steps} steps, water fields every {save_interval} steps",
            flush=True,
        )
        for chunk_size in chunk_sizes:
            (
                (water, initial["cages"], optimized["cages"], _),
                chunk_history,
            ) = advance_chunk(
                water,
                initial["cages"],
                optimized["cages"],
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

        def finalize_designs(design, history):
            return {
                "raw_design": np.asarray(design["raw_design"]),
                "center_x": np.asarray(design["center_x"]),
                "center_y": np.asarray(design["center_y"]),
                "rotation_degrees": np.asarray(design["rotation_degrees"]),
                "anchors": np.asarray(design["anchors"]),
                "mooring_rest_lengths": np.asarray(
                    design["mooring_rest_lengths"]
                ),
                "time": np.arange(steps + 1) * self.params.dt,
                **{
                    key: np.swapaxes(np.concatenate(value, axis=0), 0, 1)
                    for key, value in history.items()
                },
            }

        topology = model.topology
        return {
            "coupling": (
                "one-way; all three optimization starts share one water trajectory"
            ),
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
            "initial_designs": finalize_designs(initial, initial_history_data),
            "optimized_designs": finalize_designs(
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
        optimizer = optax.adam(schedule)

        @jax.jit
        def train_step(raw_design, optimizer_state):
            (loss, aux), gradient = jax.value_and_grad(
                objective,
                has_aux=True,
            )(raw_design)
            gradient_is_finite = jnp.all(jnp.isfinite(gradient))
            safe_gradient = jnp.where(gradient_is_finite, gradient, 0.0)
            candidate_gradient_norm = jnp.linalg.norm(safe_gradient, axis=1)
            clip_scale = jnp.minimum(
                1.0,
                1.0 / jnp.maximum(candidate_gradient_norm, 1.0e-12),
            )
            clipped_gradient = safe_gradient * clip_scale[:, None]
            updates, optimizer_state = optimizer.update(
                clipped_gradient,
                optimizer_state,
                raw_design,
            )
            next_design = optax.apply_updates(raw_design, updates)
            gradient_norm = optax.global_norm(clipped_gradient)
            return (
                next_design,
                optimizer_state,
                loss,
                aux,
                gradient,
                gradient_norm,
                gradient_is_finite,
            )

        raw_designs = self._initial_raw_designs()
        initial_raw_designs = np.asarray(raw_designs)
        optimizer_state = optimizer.init(raw_designs)
        history = {
            "batch_loss_kn": [],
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
        best = [None, None, None]
        convergence_reference_loss = None
        epochs_without_significant_improvement = 0
        epochs_completed = 0
        converged = False

        print("--- Mooring Placement Optimization ---")
        print(
            f"  Cage x range: {self.config.x_min:.1f} to "
            f"{self.config.x_max:.1f} m | Cage y range: "
            f"{self.config.y_min:.1f} to {self.config.y_max:.1f} m | "
            f"Steps: {steps} | Epochs: {epochs}"
        )
        print(
            "  Objective: three independent smooth peak losses over one "
            "shared continuous three-wave water run"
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
        print(
            "  Initial designs: "
            + "; ".join(
                f"C{index + 1}=(x={design[0]:.1f}, y={design[1]:.1f}, "
                f"rotation={design[2]:+.1f} deg)"
                for index, design in enumerate(self._initial_design_values())
            )
        )
        print(
            f"  Early stopping: minimum {self.config.minimum_epochs} epochs, "
            f"patience {self.config.convergence_patience}, relative tolerance "
            f"{self.config.convergence_relative_tolerance:g}, absolute tolerance "
            f"{self.config.convergence_absolute_tolerance:g} kN"
        )

        for epoch in range(epochs):
            candidate_raw = raw_designs
            (
                raw_designs,
                optimizer_state,
                loss,
                aux,
                gradient,
                gradient_norm,
                gradient_is_finite,
            ) = train_step(raw_designs, optimizer_state)
            if not bool(gradient_is_finite):
                raise FloatingPointError(
                    "The mooring-placement gradient is non-finite at "
                    f"epoch {epoch}: {np.asarray(gradient)}"
                )
            (
                candidate_loss,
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
                "batch_loss_kn": float(loss),
                "loss_kn": np.asarray(candidate_loss),
                "exact_peak_kn": np.asarray(exact_peak),
                "rms_kn": np.asarray(rms_total),
                "center_x": np.asarray(center_x),
                "center_y": np.asarray(center_y),
                "rotation_degrees": np.asarray(jnp.rad2deg(rotation)),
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
            epochs_completed = epoch + 1

            for candidate_index in range(3):
                candidate_values = {
                    "loss_kn": values["loss_kn"][candidate_index],
                    "exact_peak_kn": values["exact_peak_kn"][candidate_index],
                    "rms_kn": values["rms_kn"][candidate_index],
                    "center_x": values["center_x"][candidate_index],
                    "center_y": values["center_y"][candidate_index],
                    "rotation_degrees": values["rotation_degrees"][candidate_index],
                    "raw_design": values["raw_design"][candidate_index],
                    "line_peak_kn": values["line_peak_kn"][candidate_index],
                    "anchors": values["anchors"][candidate_index],
                    "attachment_xy": values["attachment_xy"][candidate_index],
                    "tension_history_kn": values["tension_history_kn"][candidate_index],
                }
                if (
                    best[candidate_index] is None
                    or candidate_values["loss_kn"]
                    < best[candidate_index]["loss_kn"]
                ):
                    best[candidate_index] = candidate_values

            if epoch % self.config.print_every == 0 or epoch == epochs - 1:
                print(
                    f"  Epoch {epoch:03d} | batch objective="
                    f"{values['batch_loss_kn']:.4f} kN | "
                    f"|grad|={values['gradient_norm']:.3e}",
                    flush=True,
                )
                for candidate_index in range(3):
                    print(
                        f"    C{candidate_index + 1}: loss="
                        f"{values['loss_kn'][candidate_index]:.4f} kN | "
                        f"exact peak={values['exact_peak_kn'][candidate_index]:.4f} "
                        f"kN | x={values['center_x'][candidate_index]:.2f} m | "
                        f"y={values['center_y'][candidate_index]:.2f} m | "
                        f"rotation={values['rotation_degrees'][candidate_index]:+.2f} deg",
                        flush=True,
                    )

            current_loss = values["batch_loss_kn"]
            if convergence_reference_loss is None:
                convergence_reference_loss = current_loss
            elif epochs_completed < self.config.minimum_epochs:
                convergence_reference_loss = min(
                    convergence_reference_loss,
                    current_loss,
                )
            else:
                required_improvement = max(
                    self.config.convergence_absolute_tolerance,
                    self.config.convergence_relative_tolerance
                    * max(abs(convergence_reference_loss), 1.0e-16),
                )
                if convergence_reference_loss - current_loss > required_improvement:
                    convergence_reference_loss = current_loss
                    epochs_without_significant_improvement = 0
                else:
                    epochs_without_significant_improvement += 1

                if (
                    epochs_without_significant_improvement
                    >= self.config.convergence_patience
                ):
                    converged = True
                    print(
                        f"  Converged after {epochs_completed} epochs: the batch "
                        "objective failed to improve by the configured tolerance "
                        f"for {self.config.convergence_patience} consecutive epochs.",
                        flush=True,
                    )
                    break

        history = {
            key: np.asarray(value)
            for key, value in history.items()
        }
        for candidate_index, candidate_best in enumerate(best):
            print(
                f"  C{candidate_index + 1} best: "
                f"x={candidate_best['center_x']:.2f} m, "
                f"y={candidate_best['center_y']:.2f} m, "
                f"rotation={candidate_best['rotation_degrees']:.2f} deg, "
                f"peak combined tension="
                f"{candidate_best['exact_peak_kn']:.4f} kN"
            )
        if not converged:
            print(f"  Reached the maximum of {epochs} epochs.")

        def best_array(key):
            return np.stack([np.asarray(candidate[key]) for candidate in best])

        result = MooringPlacementOptimizationResult(
            history=history,
            initial_center_x=history["center_x"][0],
            initial_center_y=history["center_y"][0],
            initial_rotation_degrees=history["rotation_degrees"][0],
            best_center_x=best_array("center_x"),
            best_center_y=best_array("center_y"),
            best_rotation_degrees=best_array("rotation_degrees"),
            best_loss_kn=best_array("loss_kn"),
            best_exact_peak_kn=best_array("exact_peak_kn"),
            best_rms_kn=best_array("rms_kn"),
            best_anchors=best_array("anchors"),
            best_attachment_xy=best_array("attachment_xy"),
            best_raw_design=best_array("raw_design"),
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
            epochs_completed=epochs_completed,
            converged=converged,
        )
        if archive_path is not None:
            forward_comparison = self._run_forward_comparison(
                initial_raw_designs,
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
                    "maximum_epochs": epochs,
                    "epochs_completed": epochs_completed,
                    "converged": converged,
                    "optimizer": "Optax Adam with cosine decay",
                    "objective": (
                        "sum of three independently optimized smooth maximum "
                        "combined-tension losses over one shared continuous "
                        "three-wave water run"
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
                        "candidate",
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
    """Plot losses and design trajectories for all three optimization starts."""
    history = result.history
    epochs = np.arange(history["loss_kn"].shape[0])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]
    labels = [f"Cage {index + 1}" for index in range(3)]
    fig = plt.figure(figsize=(18, 12), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=(1.6, 1.0))
    loss_axis = fig.add_subplot(grid[0, :3])
    placement_grid = grid[0, 3:].subgridspec(2, 1, height_ratios=(3.0, 1.2))
    terrain = fig.add_subplot(placement_grid[0])
    x_axis = fig.add_subplot(grid[1, :2])
    y_axis = fig.add_subplot(grid[1, 2:4])
    rotation_axis = fig.add_subplot(grid[1, 4:])

    for candidate_index, (label, color) in enumerate(zip(labels, colors)):
        loss_axis.plot(
            epochs,
            history["exact_peak_kn"][:, candidate_index],
            color=color,
            label=label,
        )
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Peak combined tension (kN)")
    loss_axis.set_title("Maximum combined mooring tension")
    loss_axis.grid(alpha=0.3)
    loss_axis.legend()

    terrain_image = terrain.imshow(
        result.bathymetry,
        origin="lower",
        extent=result.domain_extent,
        aspect="auto",
        cmap="viridis_r",
    )

    start_centers = np.column_stack((history["center_x"][0], history["center_y"][0]))
    best_centers = np.column_stack((result.best_center_x, result.best_center_y))
    for candidate_index, (label, color) in enumerate(zip(labels, colors)):
        terrain.plot(
            history["center_x"][:, candidate_index],
            history["center_y"][:, candidate_index],
            color=color,
            linewidth=2.0,
            path_effects=[
                path_effects.Stroke(linewidth=3.2, foreground="white", alpha=0.75),
                path_effects.Normal(),
            ],
            label=label,
        )
        terrain.scatter(
            *start_centers[candidate_index],
            facecolor="white",
            edgecolor=color,
            marker="o",
            s=55,
            zorder=4,
        )
        terrain.scatter(
            *best_centers[candidate_index],
            color=color,
            edgecolor="black",
            marker="*",
            s=120,
            zorder=5,
        )
    x_min, x_max, y_min, y_max = result.search_bounds
    terrain.add_patch(
        plt.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            fill=False,
            edgecolor="white",
            linestyle="--",
            linewidth=1.0,
            label="Search region",
        )
    )
    terrain.set_xlabel("x (m)")
    terrain.set_ylabel("y (m)")
    terrain.set_title("Placement paths over the optimization seabed")
    terrain.set_xlim(result.domain_extent[0], result.domain_extent[1])
    terrain.set_ylim(result.domain_extent[2], result.domain_extent[3])
    handles, _ = terrain.get_legend_handles_labels()
    start_key = Line2D(
        [], [], color="0.3", linestyle="none", marker="o", markersize=5,
        markerfacecolor="white", label="Start",
    )
    best_key = Line2D(
        [], [], color="0.3", linestyle="none", marker="*", markersize=8,
        label="Best design",
    )
    terrain.legend(
        handles=[*handles, start_key, best_key],
        fontsize=8,
        ncol=2,
        loc="best",
    )
    colorbar = fig.colorbar(terrain_image, ax=terrain, fraction=0.046, pad=0.04)
    colorbar.set_label("Depth (m)")

    # Translate each plan to its own cage centre; keep orientation and scale fixed.
    centers = np.stack((start_centers, best_centers))
    attachments = np.stack(
        (history["attachment_xy"][0], result.best_attachment_xy)
    ) - centers[:, :, None, :]
    anchors = np.stack(
        (history["anchors"][0, :, :, :2], result.best_anchors[:, :, :2])
    ) - centers[:, :, None, :]
    rotations = np.stack((history["rotation_degrees"][0], result.best_rotation_degrees))
    plan_limit = 1.12 * max(np.abs(anchors).max(), np.abs(attachments).max())
    plan_grid = placement_grid[1].subgridspec(2, 3, height_ratios=(0.15, 1.0))
    plan_heading = fig.add_subplot(plan_grid[0, :])
    plan_heading.set_axis_off()
    plan_heading.text(
        0.5, 0.5, "Mooring plans (cage-centred, same scale)",
        ha="center", va="center", transform=plan_heading.transAxes,
    )
    for candidate_index, (label, color) in enumerate(zip(labels, colors)):
        axis = fig.add_subplot(plan_grid[1, candidate_index])
        axis.set_title(label, color=color, fontsize=10)
        axis.set_xlim(-2.2 * plan_limit, 2.2 * plan_limit)
        axis.set_ylim(-plan_limit, 1.3 * plan_limit)
        axis.set_aspect("equal")
        axis.set_axis_off()
        for stage, (stage_label, linestyle, marker) in enumerate(
            (("Start", ":", "D"), ("Best", "--", "X"))
        ):
            center_x = (-1.1 if stage == 0 else 1.1) * plan_limit
            offset = (center_x, 0.0)
            attach_xy = attachments[stage, candidate_index] + offset
            anchor_xy = anchors[stage, candidate_index] + offset
            axis.add_collection(
                LineCollection(
                    np.stack((attach_xy, anchor_xy), axis=1),
                    colors=color,
                    linewidths=1.6,
                    linestyles=linestyle,
                )
            )
            axis.scatter(*attach_xy.T, color=color, s=8)
            axis.scatter(*anchor_xy.T, color=color, marker=marker, s=27)
            axis.plot(
                center_x, 0, marker="o" if stage == 0 else "*", color="0.25",
                markerfacecolor="white" if stage == 0 else "0.25", markersize=5,
            )
            axis.text(
                center_x, 1.15 * plan_limit,
                f"{stage_label} {rotations[stage, candidate_index]:+.0f}$^{{\\circ}}$",
                ha="center", va="center", fontsize=8,
            )

    def plot_design_component(axis, values, ylabel, title):
        for candidate_index, (label, color) in enumerate(zip(labels, colors)):
            axis.plot(
                epochs,
                values[:, candidate_index],
                color=color,
                label=label,
            )
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    plot_design_component(
        x_axis,
        history["center_x"],
        "Cage centre x (m)",
        "Longitudinal placement",
    )
    plot_design_component(
        y_axis,
        history["center_y"],
        "Cage centre y (m)",
        "Lateral placement",
    )
    plot_design_component(
        rotation_axis,
        history["rotation_degrees"],
        "Anchor rotation (degrees)",
        "Anchor-pattern rotation",
    )

    fig.suptitle("Three-cage mooring placement optimization")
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
