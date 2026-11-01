import jax
import jax.numpy as jnp
from jax.scipy.signal import convolve2d
import numpy as np
import optax

from breakwater_config import BUILD_ZONE, IMPACT_MASK, BreakwaterConfig
from breakwater_setup import create_initial_state, create_params, init_soliton_3d
from run_data_archive import save_topology_optimization_archive
from solver_3d import Solver3D


class TopologyOptimizer3D:
    """Topology optimizer that composes around Solver3D without changing it."""

    def __init__(self, params=None, solver=None):
        self.params = params or create_params()
        self.solver = solver or Solver3D(self.params)
        self.base_state = create_initial_state(self.params)

    def run(self, steps=8000, epochs=100, archive_path=None):
        params = self.params
        solver = self.solver
        base_state = self.base_state

        print("--- 3D Topology Optimization ---")
        print(f"  Grid: {BreakwaterConfig.NX}x{BreakwaterConfig.NY}x{BreakwaterConfig.NZ}, Steps: {steps}, Epochs: {epochs}")

        smooth_kernel = jnp.array([
            [1, 4, 7, 4, 1],
            [4, 16, 26, 16, 4],
            [7, 26, 41, 26, 7],
            [4, 16, 26, 16, 4],
            [1, 4, 7, 4, 1],
        ]) / 273.0

        @jax.checkpoint
        def step_fn(state, _):
            next_state = solver.step(state)
            wave_energy = next_state.eta**2
            return next_state, wave_energy

        def loss_fn(logits):
            raw_density = jax.nn.sigmoid(logits) * BUILD_ZONE
            density = convolve2d(raw_density, smooth_kernel, mode="same")
            h_added = (density**3) * BreakwaterConfig.MAX_HEIGHT
            modified_h = jnp.maximum(base_state.h - h_added, 0.5)

            state_init = init_soliton_3d(base_state.replace(h=modified_h), params, x0=20.0)
            _, energy_hist = jax.lax.scan(step_fn, state_init, None, length=steps)

            impact_loss = jnp.sum(energy_hist * IMPACT_MASK) * 0.01
            current_volume = jnp.sum(density * BreakwaterConfig.MAX_HEIGHT * BreakwaterConfig.DX * BreakwaterConfig.DY)
            vol_penalty = jnp.abs((current_volume - BreakwaterConfig.TARGET_VOLUME) / BreakwaterConfig.TARGET_VOLUME)
            total_loss = impact_loss + (150.0 * vol_penalty)

            return jnp.nan_to_num(total_loss, nan=1e9), (
                h_added,
                impact_loss,
                current_volume,
            )

        init_logits = jnp.ones((BreakwaterConfig.NY, BreakwaterConfig.NX)) * -3.0
        init_logits = init_logits.at[
            10:50,
            BreakwaterConfig.BUILD_START_X + 10:BreakwaterConfig.BUILD_END_X - 10,
        ].set(1.0)

        learning_rate_schedule = optax.cosine_decay_schedule(
            0.05,
            decay_steps=epochs,
            alpha=0.01,
        )
        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(learning_rate_schedule),
        )

        @jax.jit
        def train_step(logits, opt_state):
            (loss, (h_added, impact, vol)), grads = jax.value_and_grad(
                loss_fn,
                has_aux=True,
            )(logits)
            max_grad = jnp.max(jnp.abs(grads))
            updates, opt_state = optimizer.update(grads, opt_state, logits)
            logits = optax.apply_updates(logits, updates)
            return logits, opt_state, loss, h_added, impact, vol, grads, max_grad

        opt_state = optimizer.init(init_logits)
        curr_logits = init_logits
        history = {
            "loss": [],
            "impact": [],
            "volume": [],
            "h_added": [],
            "updated_logits": [],
            "gradient": [],
            "max_gradient": [],
            "learning_rate": [],
        }

        for i in range(epochs):
            (
                curr_logits,
                opt_state,
                loss,
                h_added,
                impact,
                vol,
                gradient,
                max_grad,
            ) = train_step(curr_logits, opt_state)
            history["loss"].append(float(loss))
            history["impact"].append(float(impact))
            history["volume"].append(float(vol))
            history["h_added"].append(np.array(h_added))
            history["updated_logits"].append(np.array(curr_logits))
            history["gradient"].append(np.array(gradient))
            history["max_gradient"].append(float(max_grad))
            history["learning_rate"].append(float(learning_rate_schedule(i)))
            if i % 10 == 0:
                print(
                    f"  Iter {i:03d} | Loss: {loss:.2e} | Impact: {impact:.2e} | "
                    f"Vol: {vol:.1f} | MaxGrad: {max_grad:.2e}"
                )

        history = {
            key: np.asarray(values)
            for key, values in history.items()
        }
        if archive_path is not None:
            saved_path = save_topology_optimization_archive(
                archive_path,
                history=history,
                base_state=base_state,
                params=params,
                run_config={
                    "steps_per_epoch": steps,
                    "epochs": epochs,
                    "optimizer": "Optax Adam with cosine decay",
                    "wave_x0": 20.0,
                },
            )
            print(f"  Saved optimization data: {saved_path}")
        return history, base_state


def run_topology_optimization_3d(
    steps=8000,
    epochs=100,
    archive_path=None,
):
    return TopologyOptimizer3D().run(
        steps=steps,
        epochs=epochs,
        archive_path=archive_path,
    )
