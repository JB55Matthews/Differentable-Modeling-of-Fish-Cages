"""Repeat the water-solver Taylor test with one-way coupled cage dynamics.

The input is the initial free-surface field and the objective is based on
final mooring tensions. A fixed calm-water cage state is used for every
perturbation; the full water and cage trajectory is differentiated.
"""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fish_farm import FishFarmLayout
from fish_farm_dynamics import create_single_cage_dynamics
from solver_3d import Solver3D
from taylor_gradient_benchmark_3d import (
    TaylorBenchmarkConfig,
    convergence_orders,
    initial_state,
    make_params,
    perturbation_direction,
    print_summary,
    write_csv,
)


OUTPUT_CSV = Path("taylor_cage_benchmark_3d.csv")
OUTPUT_PLOT = Path("taylor_cage_benchmark_3d.png")
DEFAULT_CONFIG = replace(TaylorBenchmarkConfig(), steps=150)
# Same perturbation sizes as the water-only Taylor test in Section 3.
EPS_VALUES = tuple(2.0 ** (-k) for k in range(3, 13))

enable_x64 = getattr(jax, "enable_x64", None)
if enable_x64 is None:
    from jax.experimental import enable_x64


def make_objective(cfg):
    params = make_params(cfg)
    base_water = initial_state(params, cfg)
    solver = Solver3D(params)
    layout = FishFarmLayout.single_cage(
        center_x=0.613 * params.nx * params.dx,
        center_y=0.517 * params.ny * params.dy,
        radius=2.5,
        draft=2.6,
    )
    cage_model, cage = create_single_cage_dynamics(layout, params, base_water.h)
    # Construction geometry is stored in float32; keep the rollout carry in float64.
    cage = jax.tree_util.tree_map(lambda arr: arr.astype(base_water.eta.dtype), cage)
    calm_water = base_water.replace(
        eta=jnp.zeros_like(base_water.eta),
        u=jnp.zeros_like(base_water.u),
        v=jnp.zeros_like(base_water.v),
        omega=jnp.zeros_like(base_water.omega),
    )
    cage0, _, _, _ = cage_model.equilibrate(cage, calm_water)

    @jax.jit
    def objective(eta0):
        def step(carry, _):
            water, cage = carry
            water = solver.step(water)
            return (water, cage_model.step(cage, water)), None

        initial = (base_water.replace(eta=eta0), cage0)
        (_, cage_final), _ = jax.lax.scan(
            jax.checkpoint(step), initial, None, length=cfg.steps,
        )
        tension_kn = cage_model.mooring_tensions(cage_final.positions) / 1000.0
        return 0.5 * jnp.mean(tension_kn**2)

    return objective, base_water.eta


@enable_x64(True)
def run_taylor_benchmark(cfg=DEFAULT_CONFIG):
    if cfg.steps < 1:
        raise ValueError("The coupled benchmark needs at least one step.")
    objective, eta0 = make_objective(cfg)
    direction = perturbation_direction(cfg)
    value0, gradient = jax.value_and_grad(objective)(eta0)
    derivative = jnp.vdot(gradient, direction)
    if not np.isfinite(float(value0)) or not np.all(np.isfinite(np.asarray(gradient))):
        raise FloatingPointError("The coupled objective or gradient is non-finite.")
    if abs(float(derivative)) * EPS_VALUES[-1] <= 1e-12 * max(1.0, abs(float(value0))):
        raise ValueError("The chosen perturbation has no measurable effect on the cage objective.")

    rows = []
    for eps in EPS_VALUES:
        perturbed = objective(eta0 + eps * direction)
        change = perturbed - value0
        if not np.isfinite(float(perturbed)):
            raise FloatingPointError(f"The perturbed rollout failed at epsilon={eps:g}.")
        rows.append({
            "epsilon": eps,
            "objective": float(perturbed),
            "first_remainder": float(jnp.abs(change)),
            "second_remainder": float(jnp.abs(change - eps * derivative)),
            "finite_difference_dir_derivative": float(change / eps),
            "ad_dir_derivative": float(derivative),
        })

    return rows, float(value0), float(derivative)


def plot_results(rows, path=OUTPUT_PLOT, *, show=True):
    eps = [row["epsilon"] for row in rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, style, label in (
        ("first_remainder", "o-", "Without gradient"),
        ("second_remainder", "s-", "With gradient"),
    ):
        errors = [row[key] for row in rows]
        # Show every point but estimate the slope over the four smallest perturbations.
        orders = convergence_orders(errors[-4:], eps[-4:])
        slope = f"{np.mean(orders):.2f}" if orders and np.all(np.isfinite(orders)) else "n/a"
        ax.loglog(eps, errors, style, label=f"{label}, slope={slope}")
    ax.set(
        title="Coupled water and cage Taylor test",
        xlabel=r"Perturbation size $\epsilon$ (m)",
        ylabel="Taylor remainder",
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    if show:
        plt.show(block=True)
    plt.close(fig)


def main(cfg=DEFAULT_CONFIG, *, show=True):
    rows, value0, derivative = run_taylor_benchmark(cfg)
    print_summary(rows, value0, derivative)
    eps = [row["epsilon"] for row in rows]
    first = np.asarray(convergence_orders([row["first_remainder"] for row in rows], eps))
    second = np.asarray(convergence_orders([row["second_remainder"] for row in rows], eps))
    good = (np.abs(first - 1.0) < 0.2) & (np.abs(second - 2.0) < 0.3)
    if np.any(good[:-2] & good[1:-1] & good[2:]):
        print("Found three successive refinements with the expected Taylor orders.")
    else:
        print("Taylor check inconclusive: no three successive refinements near orders 1 and 2.")
    write_csv(rows, OUTPUT_CSV)
    plot_results(rows, show=show)
    print(f"Saved {OUTPUT_CSV} and {OUTPUT_PLOT}")
    return rows


if __name__ == "__main__":
    main()
