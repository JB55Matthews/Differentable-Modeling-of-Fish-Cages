"""Recover three incident wave heights from four mooring-tension histories.

This is a synthetic inverse test of the differentiable coupled model:

1. Draw three different wave heights and run one continuous three-wave case.
2. Treat its four mooring-line tension histories as observations.
3. Start from three deliberately uniform height guesses.
4. Differentiate the tension-profile mismatch through the cage dynamics and
   every hydrodynamic time step, then update the heights with Optax Adam.

The target and reconstruction use the same known solver, cage, seabed, wave
release times, and headings. Only the three initial wave heights are unknown.
This is therefore an inverse-consistency test, not yet a noisy field-data
calibration. Hydrodynamic and cage equations remain in their existing modules.
"""

from __future__ import annotations

from dataclasses import dataclass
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
from fish_farm_dynamics import CageDynamicsConfig, create_single_cage_dynamics
from mooring_optimization_bathymetry import (
    MooringOptimizationBathymetryConfig,
    build_mooring_optimization_bathymetry,
)
from solver_3d import Solver3D


DEFAULT_PLOT = Path("wave_height_inverse_problem.png")


@dataclass(frozen=True)
class WaveHeightInverseConfig:
    """Wave sequence, inverse bounds, and numerical controls."""

    wave_x0: float = 35.0
    wave_headings_degrees: tuple[float, float, float] = (0.0, 12.0, -12.0)
    wave_spacing_seconds: float = 20.0
    minimum_height: float = 0.30
    maximum_height: float = 2.20
    target_height_minimum: float = 0.65
    target_height_maximum: float = 1.75
    minimum_target_separation: float = 0.15
    initial_height_guesses: tuple[float, float, float] = (1.0, 1.0, 1.0)
    random_seed: int = 7
    settling_steps: int = 1500
    checkpoint_steps: int = 100
    learning_rate: float = 0.04
    gradient_clip: float = 1.0
    minimum_tension_scale_kn: float = 0.05
    post_arrival_observation_seconds: float = 5.0
    print_every: int = 1
    minimum_epochs: int = 15
    convergence_patience: int = 8
    convergence_relative_tolerance: float = 1.0e-4
    convergence_absolute_tolerance: float = 1.0e-7

    def __post_init__(self):
        if len(self.wave_headings_degrees) != 3:
            raise ValueError("Exactly three wave headings are required.")
        if not np.all(np.isfinite(self.wave_headings_degrees)):
            raise ValueError("Wave headings must be finite.")
        if any(abs(value) > 30.0 for value in self.wave_headings_degrees):
            raise ValueError(
                "Wave headings must remain within 30 degrees because the y "
                "boundaries are impermeable walls."
            )
        if self.wave_spacing_seconds <= 0.0:
            raise ValueError("wave_spacing_seconds must be positive.")
        if not 0.0 < self.minimum_height < self.maximum_height:
            raise ValueError("Wave-height bounds must be positive and ordered.")
        if not (
            self.minimum_height
            <= self.target_height_minimum
            < self.target_height_maximum
            <= self.maximum_height
        ):
            raise ValueError("Target-height bounds must lie inside inverse bounds.")
        if self.minimum_target_separation < 0.0:
            raise ValueError("minimum_target_separation cannot be negative.")
        guesses = np.asarray(self.initial_height_guesses, dtype=float)
        if guesses.shape != (3,) or not np.all(np.isfinite(guesses)):
            raise ValueError("initial_height_guesses must contain three finite values.")
        if np.any(guesses <= self.minimum_height) or np.any(
            guesses >= self.maximum_height
        ):
            raise ValueError("Initial guesses must lie strictly inside inverse bounds.")
        if self.settling_steps < 0:
            raise ValueError("settling_steps cannot be negative.")
        if self.checkpoint_steps < 1:
            raise ValueError("checkpoint_steps must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.gradient_clip <= 0.0:
            raise ValueError("gradient_clip must be positive.")
        if self.minimum_tension_scale_kn <= 0.0:
            raise ValueError("minimum_tension_scale_kn must be positive.")
        if self.post_arrival_observation_seconds < 0.0:
            raise ValueError("post_arrival_observation_seconds cannot be negative.")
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
class WaveHeightInverseResult:
    """Recovered heights, tension histories, and optimization history."""

    history: dict[str, np.ndarray]
    true_wave_heights_m: np.ndarray
    estimated_wave_heights_m: np.ndarray
    target_tensions_kn: np.ndarray
    reconstructed_tensions_kn: np.ndarray
    simulation_time: np.ndarray
    wave_headings_degrees: np.ndarray
    wave_release_times: np.ndarray
    final_loss: float
    final_tension_rmse_kn: float
    epochs_completed: int
    converged: bool


class WaveHeightInverseSolver:
    """Infer three bounded wave heights from four tension time series."""

    def __init__(
        self,
        layout: FishFarmLayout | None = None,
        config: WaveHeightInverseConfig | None = None,
        dynamics_config: CageDynamicsConfig | None = None,
        bathymetry_config: MooringOptimizationBathymetryConfig | None = None,
        params=None,
        solver=None,
    ):
        self.params = params or create_params()
        self.solver = solver or Solver3D(self.params)
        self.layout = layout or create_default_single_cage_layout(self.params)
        self.config = config or WaveHeightInverseConfig()
        self.dynamics_config = dynamics_config or CageDynamicsConfig()
        self.bathymetry_config = (
            bathymetry_config or MooringOptimizationBathymetryConfig()
        )

        if len(self.layout.cages) != 1:
            raise ValueError("Wave-height inversion requires exactly one cage.")
        if self.dynamics_config.n_moorings != 4:
            raise ValueError("Wave-height inversion currently requires four moorings.")

        depth = build_mooring_optimization_bathymetry(
            self.params,
            self.bathymetry_config,
        )
        self.calm_water = create_initial_state(self.params).replace(h=depth)
        self.cage_model, construction_state = create_single_cage_dynamics(
            self.layout,
            self.params,
            depth,
            config=self.dynamics_config,
        )
        self.settled_cage = self._settle_cage(construction_state)
        self.wave_release_steps = tuple(
            int(round(index * self.config.wave_spacing_seconds / self.params.dt))
            for index in range(3)
        )

    def _settle_cage(self, cage):
        model = self.cage_model
        calm_water = self.calm_water

        def settle_step(state, _):
            return model.step(state, calm_water), None

        if self.config.settling_steps:
            settle = jax.jit(
                lambda state: jax.lax.scan(
                    jax.checkpoint(settle_step),
                    state,
                    None,
                    length=self.config.settling_steps,
                )[0]
            )
            cage = settle(cage)
        cage = cage.replace(velocities=jnp.zeros_like(cage.velocities))
        return jax.tree_util.tree_map(jax.lax.stop_gradient, cage)

    def _decode_heights(self, raw_heights):
        span = self.config.maximum_height - self.config.minimum_height
        return self.config.minimum_height + span * jax.nn.sigmoid(raw_heights)

    def _encode_heights(self, heights):
        heights = np.asarray(heights, dtype=float)
        fraction = (
            (heights - self.config.minimum_height)
            / (self.config.maximum_height - self.config.minimum_height)
        )
        fraction = np.clip(fraction, 1e-5, 1.0 - 1e-5)
        return jnp.asarray(np.log(fraction / (1.0 - fraction)), dtype=jnp.float32)

    def _random_target_heights(self):
        rng = np.random.default_rng(self.config.random_seed)
        for _ in range(10_000):
            heights = rng.uniform(
                self.config.target_height_minimum,
                self.config.target_height_maximum,
                size=3,
            )
            pairwise = np.abs(heights[:, None] - heights[None, :])
            np.fill_diagonal(pairwise, np.inf)
            if np.min(pairwise) >= self.config.minimum_target_separation:
                return heights
        raise ValueError(
            "Could not draw three target heights with the requested separation; "
            "widen the target range or reduce minimum_target_separation."
        )

    def _validate_steps(self, steps):
        if steps <= 0:
            raise ValueError("steps must be positive.")
        cage_x = self.layout.cages[0].center_x
        travel_distance = max(cage_x - self.config.wave_x0, 0.0)
        slowest_speed = np.sqrt(
            self.params.g * (BreakwaterConfig.H0 + self.config.minimum_height)
        )
        projected_distance = travel_distance * max(
            np.cos(np.deg2rad(value))
            for value in self.config.wave_headings_degrees
        )
        latest_arrival = (
            self.wave_release_steps[-1] * self.params.dt
            + projected_distance / slowest_speed
        )
        required_time = latest_arrival + self.config.post_arrival_observation_seconds
        actual_time = steps * self.params.dt
        if actual_time < required_time:
            required_steps = int(np.ceil(required_time / self.params.dt))
            raise ValueError(
                f"The {actual_time:.2f} s run ends before the third wave has "
                f"passed the cage. Use at least {required_steps} steps for "
                f"dt={self.params.dt:g} (about {required_time:.2f} s)."
            )

    def _make_rollout(self, steps):
        model = self.cage_model
        solver = self.solver
        chunk_steps = self.config.checkpoint_steps
        full_chunks, remainder = divmod(steps, chunk_steps)

        def rollout(heights):
            pulses = tuple(
                initialize_directional_wave(
                    self.calm_water,
                    self.params,
                    amplitude=height,
                    x0=self.config.wave_x0,
                    heading_degrees=heading,
                )
                for height, heading in zip(
                    heights,
                    self.config.wave_headings_degrees,
                )
            )
            water = pulses[0]
            cage = self.settled_cage
            step_index = jnp.asarray(0, dtype=jnp.int32)
            initial_tensions = model.mooring_tensions(cage.positions) / 1000.0
            tension_segments = [initial_tensions[None, :]]

            def inject_later_waves(current_water, current_step):
                for pulse, release_step in zip(
                    pulses[1:],
                    self.wave_release_steps[1:],
                ):
                    current_water = jax.lax.cond(
                        current_step == release_step,
                        lambda state, pulse=pulse: superimpose_wave(state, pulse),
                        lambda state: state,
                        current_water,
                    )
                return current_water

            def simulation_step(carry, _):
                water_state, cage_state, current_step = carry
                water_state = inject_later_waves(water_state, current_step)
                # Unlike placement optimization, gradients must pass through
                # the water solver because wave height changes the flow itself.
                water_state = solver.step(water_state)
                cage_state = model.step(cage_state, water_state)
                tensions = model.mooring_tensions(cage_state.positions) / 1000.0
                return (
                    water_state,
                    cage_state,
                    current_step + 1,
                ), tensions

            def simulation_chunk(carry, _):
                return jax.lax.scan(
                    simulation_step,
                    carry,
                    None,
                    length=chunk_steps,
                )

            carry = (water, cage, step_index)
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
            return jnp.concatenate(tension_segments, axis=0)

        return jax.jit(rollout)

    def run(
        self,
        steps: int = 4000,
        epochs: int = 30,
        true_wave_heights=None,
    ) -> WaveHeightInverseResult:
        """Generate target tensions and infer the three incident heights."""
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        self._validate_steps(steps)
        if true_wave_heights is None:
            true_heights = self._random_target_heights()
        else:
            true_heights = np.asarray(true_wave_heights, dtype=float)
            if true_heights.shape != (3,) or not np.all(np.isfinite(true_heights)):
                raise ValueError("true_wave_heights must contain three finite values.")
            if np.any(true_heights < self.config.minimum_height) or np.any(
                true_heights > self.config.maximum_height
            ):
                raise ValueError("True heights must lie inside the inverse bounds.")

        rollout = self._make_rollout(steps)
        target_tensions = rollout(jnp.asarray(true_heights, dtype=jnp.float32))
        target_tensions_np = np.asarray(target_tensions)
        if not np.all(np.isfinite(target_tensions_np)):
            raise FloatingPointError("The synthetic target simulation is non-finite.")
        tension_scale = jnp.maximum(
            jnp.std(target_tensions, axis=0),
            self.config.minimum_tension_scale_kn,
        )

        def objective(raw_heights):
            heights = self._decode_heights(raw_heights)
            predicted = rollout(heights)
            residual = predicted - target_tensions
            normalized_loss = jnp.mean((residual / tension_scale) ** 2)
            tension_rmse = jnp.sqrt(jnp.mean(residual**2))
            return normalized_loss, (heights, tension_rmse)

        # There are only three bounded unknowns. A full-run cosine decay made
        # the updates too small while the height gradient was still clearly
        # nonzero, so keep Adam's step size constant for this inverse problem.
        schedule = optax.constant_schedule(self.config.learning_rate)
        optimizer = optax.chain(
            optax.clip_by_global_norm(self.config.gradient_clip),
            optax.adam(schedule),
        )

        @jax.jit
        def train_step(raw_heights, optimizer_state):
            (loss, aux), gradient = jax.value_and_grad(
                objective,
                has_aux=True,
            )(raw_heights)
            gradient_is_finite = jnp.all(jnp.isfinite(gradient))
            safe_gradient = jnp.where(gradient_is_finite, gradient, 0.0)
            updates, optimizer_state = optimizer.update(
                safe_gradient,
                optimizer_state,
                raw_heights,
            )
            next_heights = optax.apply_updates(raw_heights, updates)
            return (
                next_heights,
                optimizer_state,
                loss,
                aux,
                gradient,
                optax.global_norm(safe_gradient),
                gradient_is_finite,
            )

        evaluate = jax.jit(objective)
        raw_heights = self._encode_heights(self.config.initial_height_guesses)
        optimizer_state = optimizer.init(raw_heights)
        history = {
            "epoch": [],
            "loss": [],
            "tension_rmse_kn": [],
            "estimated_heights_m": [],
            "gradient": [],
            "gradient_norm": [],
            "learning_rate": [],
        }
        best = None
        convergence_reference_loss = None
        epochs_without_significant_improvement = 0
        epochs_completed = 0
        converged = False

        print("--- Three-Wave Height Inverse Problem ---")
        print(
            f"  Steps: {steps} | Epochs: {epochs} | dt={self.params.dt:g} s | "
            "Observations: four complete mooring-tension profiles"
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
            "  Hidden target heights: "
            + ", ".join(f"{value:.3f} m" for value in true_heights)
        )
        print(
            f"  Early stopping: minimum {self.config.minimum_epochs} epochs, "
            f"patience {self.config.convergence_patience}, relative tolerance "
            f"{self.config.convergence_relative_tolerance:g}, absolute tolerance "
            f"{self.config.convergence_absolute_tolerance:g}"
        )

        def record(
            epoch,
            loss,
            heights,
            rmse,
            gradient,
            gradient_norm,
            learning_rate,
            raw_candidate,
        ):
            nonlocal best
            values = {
                "epoch": int(epoch),
                "loss": float(loss),
                "tension_rmse_kn": float(rmse),
                "estimated_heights_m": np.asarray(heights),
                "gradient": np.asarray(gradient),
                "gradient_norm": float(gradient_norm),
                "learning_rate": float(learning_rate),
                "raw_heights": np.asarray(raw_candidate),
            }
            for key in history:
                history[key].append(values[key])
            if best is None or values["loss"] < best["loss"]:
                best = values

        for epoch in range(epochs):
            candidate_raw = raw_heights
            (
                raw_heights,
                optimizer_state,
                loss,
                (heights, tension_rmse),
                gradient,
                gradient_norm,
                gradient_is_finite,
            ) = train_step(raw_heights, optimizer_state)
            if not bool(gradient_is_finite):
                raise FloatingPointError(
                    "The wave-height gradient is non-finite at epoch "
                    f"{epoch}: {np.asarray(gradient)}"
                )
            record(
                epoch,
                loss,
                heights,
                tension_rmse,
                gradient,
                gradient_norm,
                schedule(epoch),
                candidate_raw,
            )
            epochs_completed = epoch + 1
            current_loss = float(loss)

            if epoch % self.config.print_every == 0 or epoch == epochs - 1:
                print(
                    f"  Epoch {epoch:03d} | loss={float(loss):.4e} | "
                    f"tension RMSE={float(tension_rmse):.4f} kN | heights="
                    + "["
                    + ", ".join(f"{value:.3f}" for value in np.asarray(heights))
                    + f"] m | |grad|={float(gradient_norm):.3e}",
                    flush=True,
                )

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
                        f"  Converged after {epochs_completed} epochs: loss failed "
                        "to improve by the configured tolerance for "
                        f"{self.config.convergence_patience} consecutive epochs.",
                        flush=True,
                    )
                    break

        final_loss, (final_heights, final_rmse) = evaluate(raw_heights)
        zero_gradient = np.zeros(3, dtype=float)
        record(
            epochs_completed,
            final_loss,
            final_heights,
            final_rmse,
            zero_gradient,
            0.0,
            schedule(epochs_completed),
            raw_heights,
        )
        history = {key: np.asarray(values) for key, values in history.items()}

        best_raw = jnp.asarray(best["raw_heights"])
        estimated_heights = self._decode_heights(best_raw)
        reconstructed_tensions = rollout(estimated_heights)
        final_residual = reconstructed_tensions - target_tensions
        final_rmse = float(jnp.sqrt(jnp.mean(final_residual**2)))

        print(
            "  Recovered heights: "
            + ", ".join(
                f"{value:.3f} m" for value in np.asarray(estimated_heights)
            )
        )
        print(f"  Final four-line tension RMSE: {final_rmse:.5f} kN")
        if not converged:
            print(f"  Reached the maximum of {epochs} epochs.")

        return WaveHeightInverseResult(
            history=history,
            true_wave_heights_m=np.asarray(true_heights),
            estimated_wave_heights_m=np.asarray(estimated_heights),
            target_tensions_kn=target_tensions_np,
            reconstructed_tensions_kn=np.asarray(reconstructed_tensions),
            simulation_time=np.arange(steps + 1) * self.params.dt,
            wave_headings_degrees=np.asarray(
                self.config.wave_headings_degrees,
                dtype=float,
            ),
            wave_release_times=np.asarray(self.wave_release_steps) * self.params.dt,
            final_loss=float(best["loss"]),
            final_tension_rmse_kn=final_rmse,
            epochs_completed=epochs_completed,
            converged=converged,
        )


def plot_wave_height_inverse_result(
    result: WaveHeightInverseResult,
    path: str | Path = DEFAULT_PLOT,
    show: bool = True,
):
    """Plot convergence and target-versus-reconstructed tensions."""
    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    epochs = result.history["epoch"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    axes[0, 0].semilogy(epochs, np.maximum(result.history["loss"], 1e-16))
    axes[0, 0].set_title("Normalized tension-profile loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Mean squared error")

    for wave_index in range(3):
        color = colors[wave_index]
        axes[0, 1].plot(
            epochs,
            result.history["estimated_heights_m"][:, wave_index],
            color=color,
            label=f"Wave {wave_index + 1} estimate",
        )
        axes[0, 1].axhline(
            result.true_wave_heights_m[wave_index],
            color=color,
            linestyle="--",
            alpha=0.8,
            label=f"Wave {wave_index + 1} target",
        )
    axes[0, 1].set_title("Wave-height recovery")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Initial wave height (m)")
    axes[0, 1].legend(fontsize=8, ncol=2)

    positions = np.arange(3)
    width = 0.36
    axes[0, 2].bar(
        positions - width / 2,
        result.true_wave_heights_m,
        width,
        label="Target",
    )
    axes[0, 2].bar(
        positions + width / 2,
        result.estimated_wave_heights_m,
        width,
        label="Recovered",
    )
    axes[0, 2].set_xticks(positions, ["Wave 1", "Wave 2", "Wave 3"])
    axes[0, 2].set_ylabel("Initial wave height (m)")
    axes[0, 2].set_title("Final inverse estimate")
    axes[0, 2].legend()

    target_total = np.sum(result.target_tensions_kn, axis=1)
    reconstructed_total = np.sum(result.reconstructed_tensions_kn, axis=1)
    axes[1, 0].plot(result.simulation_time, target_total, label="Target")
    axes[1, 0].plot(
        result.simulation_time,
        reconstructed_total,
        linestyle="--",
        label="Reconstructed",
    )
    axes[1, 0].set_title("Combined mooring tension")
    axes[1, 0].set_xlabel("Simulation time (s)")
    axes[1, 0].set_ylabel("Sum of line tensions (kN)")
    axes[1, 0].legend()

    for line_index in range(4):
        color = colors[line_index]
        axes[1, 1].plot(
            result.simulation_time,
            result.target_tensions_kn[:, line_index],
            color=color,
            label=f"M{line_index + 1} target",
        )
        axes[1, 1].plot(
            result.simulation_time,
            result.reconstructed_tensions_kn[:, line_index],
            color=color,
            linestyle="--",
            label=f"M{line_index + 1} reconstructed",
        )
    axes[1, 1].set_title("Individual line-tension profiles")
    axes[1, 1].set_xlabel("Simulation time (s)")
    axes[1, 1].set_ylabel("Tension (kN)")
    axes[1, 1].legend(fontsize=8, ncol=2)

    residual = result.reconstructed_tensions_kn - result.target_tensions_kn
    for line_index in range(4):
        axes[1, 2].plot(
            result.simulation_time,
            residual[:, line_index],
            label=f"M{line_index + 1}",
        )
    axes[1, 2].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 2].set_title(
        f"Tension residuals (RMSE {result.final_tension_rmse_kn:.4f} kN)"
    )
    axes[1, 2].set_xlabel("Simulation time (s)")
    axes[1, 2].set_ylabel("Reconstructed - target (kN)")
    axes[1, 2].legend()

    for axis in axes[1, :]:
        for release_time in result.wave_release_times:
            axis.axvline(release_time, color="0.5", linestyle=":", alpha=0.5)
    for axis in axes.flat:
        axis.grid(alpha=0.25)

    figure.suptitle("Inverse recovery of three incident wave heights")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    if show:
        plt.show(block=True)
    plt.close(figure)
    return figure


def run_wave_height_inverse_problem(
    steps: int = 4000,
    epochs: int = 30,
    true_wave_heights=None,
    config: WaveHeightInverseConfig | None = None,
    plot_path: str | Path = DEFAULT_PLOT,
    show: bool = True,
    **solver_kwargs,
) -> WaveHeightInverseResult:
    """Run the complete synthetic inverse experiment and plot its result."""
    inverse_solver = WaveHeightInverseSolver(config=config, **solver_kwargs)
    result = inverse_solver.run(
        steps=steps,
        epochs=epochs,
        true_wave_heights=true_wave_heights,
    )
    plot_wave_height_inverse_result(result, path=plot_path, show=show)
    return result
