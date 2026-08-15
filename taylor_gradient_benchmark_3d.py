"""Taylor-gradient benchmark for differentiating through Solver3D.

This file checks whether the gradient produced by JAX through the full solver
rollout is actually consistent with the solver's input-output behaviour.

The input being tested is the initial free surface, eta0. The benchmark:

1. Builds an initial 3D flow state.
2. Defines a scalar objective J(eta0) by running Solver3D for several time
   steps and measuring final wave/velocity energy in a target region.
3. Uses JAX to compute grad J with respect to eta0 through every solver step.
4. Perturbs eta0 in a smooth direction d by different sizes eps.
5. Compares the actual objective change with the gradient's linear prediction.

If the gradient is correct, then:

    J(eta0 + eps*d) - J(eta0) - eps * gradJ.dot(d)

should shrink like eps^2. This is the Taylor test. It does not prove the PDE is
physically correct; it verifies that differentiating through the implemented
time-stepping code is working.

Run:
    python taylor_gradient_benchmark_3d.py

Expected result:
    first-order remainder  |J(m + eps*d) - J(m)|                  ~ O(eps)
    second-order remainder |J(m + eps*d) - J(m) - eps*gradJ.dot(d)| ~ O(eps^2)

Outputs:
    taylor_gradient_benchmark_3d.csv
    taylor_gradient_benchmark_3d.png
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D
from solver_3d import Solver3D


OUTPUT_CSV = Path("taylor_gradient_benchmark_3d.csv")
OUTPUT_PLOT = Path("taylor_gradient_benchmark_3d.png")


@dataclass(frozen=True)
class TaylorBenchmarkConfig:
    nx: int = 50
    ny: int = 20
    nz: int = 5
    dx: float = 1.0
    dy: float = 1.0
    dt: float = 0.002
    steps: int = 250
    depth: float = 5.0
    gravity: float = 9.81
    nu_v: float = 0.001
    eta_amp: float = 0.08
    u_amp: float = 0.20
    v_amp: float = 0.06
    shear: float = 0.20
    objective_velocity_weight: float = 1.0e-3


def make_params(cfg: TaylorBenchmarkConfig) -> SimParams3D:
    return SimParams3D(
        nx=cfg.nx,
        ny=cfg.ny,
        nz=cfg.nz,
        dx=cfg.dx,
        dy=cfg.dy,
        dt=cfg.dt,
        g=cfg.gravity,
        nu_v=cfg.nu_v,
        nu_h=0.0,
    )


def coordinates(cfg: TaylorBenchmarkConfig):
    lx = cfg.nx * cfg.dx
    ly = cfg.ny * cfg.dy
    x_c = (jnp.arange(cfg.nx) + 0.5) * cfg.dx
    y_c = (jnp.arange(cfg.ny) + 0.5) * cfg.dy
    x_u = jnp.arange(cfg.nx + 1) * cfg.dx
    y_u = y_c
    x_v = x_c
    y_v = jnp.arange(cfg.ny + 1) * cfg.dy
    return lx, ly, jnp.meshgrid(x_c, y_c), jnp.meshgrid(x_u, y_u), jnp.meshgrid(x_v, y_v)


def initial_state(params: SimParams3D, cfg: TaylorBenchmarkConfig) -> SimState3D:
    lx, ly, (x_c, y_c), (x_u, y_u), (x_v, y_v) = coordinates(cfg)

    eta0 = (
        cfg.eta_amp
        * jnp.sin(jnp.pi * x_c / lx) ** 2
        * jnp.sin(jnp.pi * y_c / ly) ** 2
    )

    u_2d = (
        cfg.u_amp
        * jnp.sin(jnp.pi * x_u / lx) ** 2
        * (0.85 + 0.15 * jnp.sin(jnp.pi * y_u / ly) ** 2)
    )
    v_2d = (
        cfg.v_amp
        * jnp.sin(jnp.pi * y_v / ly) ** 2
        * jnp.sin(jnp.pi * x_v / lx) ** 2
    )

    sigma_fraction = (jnp.arange(params.nz) + 0.5) / params.nz
    profile = 1.0 + cfg.shear * (0.5 - sigma_fraction)
    profile = profile / jnp.mean(profile)

    u = u_2d[None, :, :] * profile[:, None, None]
    v = v_2d[None, :, :] * profile[:, None, None]
    h = jnp.ones((params.ny, params.nx)) * cfg.depth
    omega = jnp.zeros((params.nz + 1, params.ny, params.nx))
    is_wet = jnp.ones((params.ny, params.nx))

    return SimState3D(eta=eta0, u=u, v=v, omega=omega, h=h, is_wet=is_wet)


def perturbation_direction(cfg: TaylorBenchmarkConfig):
    """Smooth direction used to perturb eta0 for the Taylor test."""
    lx = cfg.nx * cfg.dx
    ly = cfg.ny * cfg.dy
    x = (jnp.arange(cfg.nx) + 0.5) * cfg.dx
    y = (jnp.arange(cfg.ny) + 0.5) * cfg.dy
    x_c, y_c = jnp.meshgrid(x, y)
    direction = (
        jnp.sin(2.0 * jnp.pi * x_c / lx)
        * jnp.sin(jnp.pi * y_c / ly) ** 2
        + 0.25 * jnp.sin(3.0 * jnp.pi * x_c / lx) * jnp.sin(2.0 * jnp.pi * y_c / ly)
    )
    return direction / jnp.sqrt(jnp.mean(direction**2))


def objective_mask(cfg: TaylorBenchmarkConfig):
    """Region where final eta contributes most directly to the scalar objective."""
    mask = jnp.zeros((cfg.ny, cfg.nx))
    x0 = cfg.nx // 2
    x1 = min(cfg.nx, x0 + cfg.nx // 4)
    y0 = cfg.ny // 4
    y1 = cfg.ny - y0
    return mask.at[y0:y1, x0:x1].set(1.0)


def make_objective(params: SimParams3D, cfg: TaylorBenchmarkConfig):
    solver = Solver3D(params)
    base_state = initial_state(params, cfg)
    mask = objective_mask(cfg)

    @jax.jit
    def rollout(state):
        # This is the differentiable solver trajectory.
        def body(carry, _):
            return solver.step(carry), None

        final_state, _ = jax.lax.scan(body, state, None, length=cfg.steps)
        return final_state

    @jax.jit
    def objective(eta0):
        # eta0 is the input being differentiated. Everything below is part of
        # the computational graph used by jax.value_and_grad.
        state0 = base_state.replace(eta=eta0)
        final = rollout(state0)

        # Scalar output J(eta0): final wave energy in the mask plus a small
        # velocity-energy term so the objective depends on more than eta alone.
        eta_loss = 0.5 * jnp.mean((final.eta * mask) ** 2)
        velocity_loss = 0.5 * cfg.objective_velocity_weight * (
            jnp.mean(final.u**2) + jnp.mean(final.v**2)
        )
        return eta_loss + velocity_loss

    return objective, base_state.eta


def convergence_orders(values, eps_values):
    values = np.asarray(values, dtype=float)
    eps_values = np.asarray(eps_values, dtype=float)
    orders = []
    for i in range(len(values) - 1):
        if values[i] <= 0.0 or values[i + 1] <= 0.0:
            orders.append(np.nan)
        else:
            orders.append(np.log(values[i] / values[i + 1]) / np.log(eps_values[i] / eps_values[i + 1]))
    return orders


def run_taylor_benchmark(cfg: TaylorBenchmarkConfig):
    params = make_params(cfg)
    objective, eta0 = make_objective(params, cfg)
    direction = perturbation_direction(cfg)

    # Differentiate through the full rollout to get dJ/deta0.
    value0, gradient = jax.value_and_grad(objective)(eta0)
    value0.block_until_ready()

    # This is the gradient's predicted objective change per unit eps in the
    # chosen perturbation direction.
    directional_derivative = jnp.vdot(gradient, direction)
    eps_values = np.array([2.0 ** (-k) for k in range(3, 13)], dtype=float)

    rows = []
    for eps in eps_values:
        # Run the nonlinear model at the perturbed initial condition.
        perturbed = objective(eta0 + eps * direction)

        # Without using the gradient, the objective change should be O(eps).
        first = jnp.abs(perturbed - value0)

        # After subtracting the gradient's linear prediction, the remaining
        # Taylor error should be O(eps^2) if the gradient is correct.
        second = jnp.abs(perturbed - value0 - eps * directional_derivative)
        finite_difference = (perturbed - value0) / eps
        rows.append({
            "epsilon": eps,
            "objective": float(perturbed),
            "first_remainder": float(first),
            "second_remainder": float(second),
            "finite_difference_dir_derivative": float(finite_difference),
            "ad_dir_derivative": float(directional_derivative),
        })

    return rows, float(value0), float(directional_derivative)


def write_csv(rows, path: Path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows, path: Path):
    eps = np.array([row["epsilon"] for row in rows])
    first = np.array([row["first_remainder"] for row in rows])
    second = np.array([row["second_remainder"] for row in rows])

    first_orders = convergence_orders(first, eps)
    second_orders = convergence_orders(second, eps)
    first_label = f"without gradient, slope~{np.nanmean(first_orders[-4:]):.2f}"
    second_label = f"with gradient, slope~{np.nanmean(second_orders[-4:]):.2f}"

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(eps, first, "o-", label=first_label)
    ax.loglog(eps, second, "s-", label=second_label)
    ax.set_xlabel("Perturbation size epsilon")
    ax.set_ylabel("Taylor remainder")
    ax.set_title("Solver3D Differentiability Taylor Benchmark")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show(block=True)
    plt.close(fig)


def print_summary(rows, value0, directional_derivative):
    first = [row["first_remainder"] for row in rows]
    second = [row["second_remainder"] for row in rows]
    first_orders = convergence_orders(first, [row["epsilon"] for row in rows])
    second_orders = convergence_orders(second, [row["epsilon"] for row in rows])

    print(f"Base objective J(m): {value0:.8e}")
    print(f"AD directional derivative gradJ.dot(dm): {directional_derivative:.8e}")
    print("epsilon      first_rem     second_rem    first_order  second_order")
    for i, row in enumerate(rows):
        first_order = first_orders[i - 1] if i > 0 else np.nan
        second_order = second_orders[i - 1] if i > 0 else np.nan
        print(
            f"{row['epsilon']:.3e}  {row['first_remainder']:.3e}  "
            f"{row['second_remainder']:.3e}  {first_order:10.3f}  {second_order:11.3f}"
        )


def main():
    cfg = TaylorBenchmarkConfig()
    rows, value0, directional_derivative = run_taylor_benchmark(cfg)
    write_csv(rows, OUTPUT_CSV)
    plot_results(rows, OUTPUT_PLOT)
    print_summary(rows, value0, directional_derivative)
    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
