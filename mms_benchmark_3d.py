"""MMS convergence benchmark for the 3D hydrostatic solver.

This file is intentionally separate from the application scripts. It uses only
the public Solver3D.step API, then wraps that step with manufactured source
terms so a known smooth solution is the target.

Run:
    python mms_benchmark_3d.py

Optional:
    python mms_benchmark_3d.py --resolutions 50 75 100 150

Outputs:
    mms_3d_spatial_convergence.csv
    mms_3d_spatial_convergence.png

The convergence plot is also shown interactively after it is saved.
"""
from __future__ import annotations

import argparse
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


DEFAULT_RESOLUTIONS = (50, 75, 100, 150)
DEFAULT_OUTPUT_CSV = Path("mms_3d_spatial_convergence.csv")
DEFAULT_OUTPUT_PLOT = Path("mms_3d_spatial_convergence.png")


@dataclass(frozen=True)
class MMSConfig:
    """Solver-like MMS defaults.

    The 150 m by 60 m domain, 5 vertical layers, 1 m reference grid spacing,
    0.002 s reference time step, 5 m depth, and viscosity match the current
    3D solver setup. The time step scales as dx^2 during refinement so the
    spatial convergence plot is not dominated by explicit time-stepping error.
    """
    length_x: float = 150.0
    length_y: float = 60.0
    depth: float = 5.0
    gravity: float = 9.81
    nz: int = 5
    reference_dx: float = 1.0
    reference_dt: float = 0.002
    eta_amp: float = 0.25
    u_amp: float = 0.25
    v_amp: float = -0.20
    frequency: float = 2.0
    final_time: float = 0.1
    nu_v: float = 0.001
    # Solver3D.step currently does not apply horizontal_diffusion, so this is
    # kept off to make the manufactured PDE match the code path being tested.
    nu_h: float = 0.0


def shape_for_resolution(nx: int, cfg: MMSConfig):
    if nx <= 0:
        raise ValueError("resolution values must be positive")
    ny = max(4, int(round(nx * cfg.length_y / cfg.length_x)))
    return nx, ny


def timestep_for_grid(dx: float, dy: float, cfg: MMSConfig):
    h = min(dx, dy)
    target_dt = cfg.reference_dt * (h / cfg.reference_dx) ** 2
    n_steps = max(1, int(np.ceil(cfg.final_time / target_dt)))
    return cfg.final_time / n_steps, n_steps


def cell_center_coords(params: SimParams3D):
    x = (jnp.arange(params.nx) + 0.5) * params.dx
    y = (jnp.arange(params.ny) + 0.5) * params.dy
    return jnp.meshgrid(x, y)


def u_face_coords(params: SimParams3D):
    x = jnp.arange(params.nx + 1) * params.dx
    y = (jnp.arange(params.ny) + 0.5) * params.dy
    return jnp.meshgrid(x, y)


def v_face_coords(params: SimParams3D):
    x = (jnp.arange(params.nx) + 0.5) * params.dx
    y = jnp.arange(params.ny + 1) * params.dy
    return jnp.meshgrid(x, y)


def manufactured_values(x, y, t, cfg: MMSConfig):
    """Exact eta/u/v and derivatives at arbitrary horizontal points."""
    pi = jnp.pi
    kx1 = pi / cfg.length_x
    ky1 = pi / cfg.length_y
    kx2 = 2.0 * pi / cfg.length_x
    ky2 = 2.0 * pi / cfg.length_y
    wt = cfg.frequency * t

    sin_wt = jnp.sin(wt)
    cos_wt = jnp.cos(wt)

    sin_x1 = jnp.sin(kx1 * x)
    cos_x1 = jnp.cos(kx1 * x)
    sin_y1 = jnp.sin(ky1 * y)
    cos_y1 = jnp.cos(ky1 * y)
    sin_x2 = jnp.sin(kx2 * x)
    cos_x2 = jnp.cos(kx2 * x)
    sin_y2 = jnp.sin(ky2 * y)
    cos_y2 = jnp.cos(ky2 * y)

    eta = cfg.eta_amp * sin_x1**2 * sin_y1**2 * cos_wt
    eta_t = -cfg.eta_amp * cfg.frequency * sin_x1**2 * sin_y1**2 * sin_wt
    eta_x = cfg.eta_amp * kx1 * jnp.sin(2.0 * kx1 * x) * sin_y1**2 * cos_wt
    eta_y = cfg.eta_amp * ky1 * sin_x1**2 * jnp.sin(2.0 * ky1 * y) * cos_wt

    u = cfg.u_amp * sin_x1**2 * sin_y2 * sin_wt
    u_t = cfg.u_amp * cfg.frequency * sin_x1**2 * sin_y2 * cos_wt
    u_x = cfg.u_amp * kx1 * jnp.sin(2.0 * kx1 * x) * sin_y2 * sin_wt
    u_y = cfg.u_amp * sin_x1**2 * ky2 * cos_y2 * sin_wt

    v = cfg.v_amp * sin_x2 * sin_y1**2 * sin_wt
    v_t = cfg.v_amp * cfg.frequency * sin_x2 * sin_y1**2 * cos_wt
    v_x = cfg.v_amp * kx2 * cos_x2 * sin_y1**2 * sin_wt
    v_y = cfg.v_amp * sin_x2 * ky1 * jnp.sin(2.0 * ky1 * y) * sin_wt

    return {
        "eta": eta, "eta_t": eta_t, "eta_x": eta_x, "eta_y": eta_y,
        "u": u, "u_t": u_t, "u_x": u_x, "u_y": u_y,
        "v": v, "v_t": v_t, "v_x": v_x, "v_y": v_y,
    }


def exact_state(params: SimParams3D, cfg: MMSConfig, t) -> SimState3D:
    x_c, y_c = cell_center_coords(params)
    x_u, y_u = u_face_coords(params)
    x_v, y_v = v_face_coords(params)

    eta = manufactured_values(x_c, y_c, t, cfg)["eta"]
    u_2d = manufactured_values(x_u, y_u, t, cfg)["u"]
    v_2d = manufactured_values(x_v, y_v, t, cfg)["v"]

    u = jnp.broadcast_to(u_2d[None, :, :], (params.nz, params.ny, params.nx + 1))
    v = jnp.broadcast_to(v_2d[None, :, :], (params.nz, params.ny + 1, params.nx))
    h = jnp.ones((params.ny, params.nx)) * cfg.depth
    omega = jnp.zeros((params.nz + 1, params.ny, params.nx))
    is_wet = jnp.ones((params.ny, params.nx))

    return SimState3D(eta=eta, u=u, v=v, omega=omega, h=h, is_wet=is_wet)


def manufactured_sources(params: SimParams3D, cfg: MMSConfig, t):
    """Strong-form MMS source terms for the hydrostatic shallow-water system.

    The benchmark uses a depth-uniform velocity profile, so vertical advection
    and vertical diffusion vanish for the exact solution.
    """
    x_c, y_c = cell_center_coords(params)
    c = manufactured_values(x_c, y_c, t, cfg)
    depth = cfg.depth + c["eta"]

    eta_source = (
        c["eta_t"]
        + c["u_x"] * depth + c["u"] * c["eta_x"]
        + c["v_y"] * depth + c["v"] * c["eta_y"]
    )

    x_u, y_u = u_face_coords(params)
    uvals = manufactured_values(x_u, y_u, t, cfg)
    u_source_2d = (
        uvals["u_t"]
        + uvals["u"] * uvals["u_x"]
        + uvals["v"] * uvals["u_y"]
        + cfg.gravity * uvals["eta_x"]
    )

    x_v, y_v = v_face_coords(params)
    vvals = manufactured_values(x_v, y_v, t, cfg)
    v_source_2d = (
        vvals["v_t"]
        + vvals["u"] * vvals["v_x"]
        + vvals["v"] * vvals["v_y"]
        + cfg.gravity * vvals["eta_y"]
    )

    u_source = jnp.broadcast_to(
        u_source_2d[None, :, :],
        (params.nz, params.ny, params.nx + 1),
    )
    v_source = jnp.broadcast_to(
        v_source_2d[None, :, :],
        (params.nz, params.ny + 1, params.nx),
    )
    return eta_source, u_source, v_source


def apply_wall_boundaries(state: SimState3D) -> SimState3D:
    u = state.u.at[:, :, 0].set(0.0).at[:, :, -1].set(0.0)
    v = state.v.at[:, 0, :].set(0.0).at[:, -1, :].set(0.0)
    return state.replace(u=u, v=v)


def forced_solver_step(solver: Solver3D, params: SimParams3D, cfg: MMSConfig, state: SimState3D, t):
    """Advance one MMS-forced step using Solver3D.step as the unforced operator."""
    state = solver.step(state)
    eta_source, u_source, v_source = manufactured_sources(params, cfg, t)

    state = state.replace(
        eta=state.eta + params.dt * eta_source,
        u=state.u + params.dt * u_source,
        v=state.v + params.dt * v_source,
        omega=jnp.zeros_like(state.omega),
    )
    return apply_wall_boundaries(state)


def l2_rms_error(actual, exact):
    return jnp.sqrt(jnp.mean((actual - exact) ** 2))


def state_errors(actual: SimState3D, exact: SimState3D):
    eta_err = l2_rms_error(actual.eta, exact.eta)
    u_err = l2_rms_error(actual.u, exact.u)
    v_err = l2_rms_error(actual.v, exact.v)
    total = jnp.sqrt((eta_err**2 + u_err**2 + v_err**2) / 3.0)
    return eta_err, u_err, v_err, total


def run_resolution(nx: int, cfg: MMSConfig):
    nx, ny = shape_for_resolution(nx, cfg)
    dx = cfg.length_x / nx
    dy = cfg.length_y / ny
    dt, n_steps = timestep_for_grid(dx, dy, cfg)

    params = SimParams3D(
        nx=nx,
        ny=ny,
        nz=cfg.nz,
        dx=dx,
        dy=dy,
        dt=dt,
        g=cfg.gravity,
        nu_v=cfg.nu_v,
        nu_h=cfg.nu_h,
    )
    solver = Solver3D(params)
    initial = exact_state(params, cfg, 0.0)

    @jax.jit
    def advance(state):
        def body(carry, step_idx):
            t = step_idx * params.dt
            return forced_solver_step(solver, params, cfg, carry, t), None

        final_state, _ = jax.lax.scan(body, state, jnp.arange(n_steps))
        return final_state

    final = advance(initial)
    final.eta.block_until_ready()

    exact = exact_state(params, cfg, cfg.final_time)
    eta_err, u_err, v_err, total_err = state_errors(final, exact)

    return {
        "nx": nx,
        "ny": ny,
        "nz": cfg.nz,
        "h": max(dx, dy),
        "dt": dt,
        "steps": n_steps,
        "eta_l2": float(eta_err),
        "u_l2": float(u_err),
        "v_l2": float(v_err),
        "total_l2": float(total_err),
    }


def convergence_slope(h_values, errors):
    h_values = np.asarray(h_values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    valid = np.isfinite(errors) & (errors > 0.0)
    if valid.sum() < 2:
        return np.nan
    slope, _ = np.polyfit(np.log(h_values[valid]), np.log(errors[valid]), 1)
    return slope


def write_csv(rows, path: Path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(rows, path: Path):
    h = np.array([row["h"] for row in rows])

    curves = [
        ("eta", np.array([row["eta_l2"] for row in rows]), "o"),
        ("u", np.array([row["u_l2"] for row in rows]), "s"),
        ("v", np.array([row["v_l2"] for row in rows]), "^"),
        ("combined", np.array([row["total_l2"] for row in rows]), "D"),
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, errors, marker in curves:
        slope = convergence_slope(h, errors)
        ax.loglog(h, errors, marker=marker, linewidth=2, label=f"{label} slope={slope:.2f}")

    ax.set_xlabel("Grid spacing h")
    ax.set_ylabel("L2 RMS error")
    ax.set_title("3D Solver MMS Spatial Convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show(block=True)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Run a 3D solver MMS convergence benchmark.")
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=DEFAULT_RESOLUTIONS,
        help="x-cell counts for the 150 m by 60 m domain; y-cells keep the same aspect ratio",
    )
    args = parser.parse_args()
    if len(args.resolutions) < 2:
        parser.error("provide at least two resolutions for a convergence fit")
    return args


def main(resolutions=DEFAULT_RESOLUTIONS):
    cfg = MMSConfig()

    rows = []
    print(
        f"3D solver MMS benchmark: domain={cfg.length_x:g}m x {cfg.length_y:g}m, "
        f"nz={cfg.nz}, H0={cfg.depth:g}m, dt={cfg.reference_dt:g}s at 1m"
    )
    for n in resolutions:
        row = run_resolution(nx=n, cfg=cfg)
        rows.append(row)
        print(
            f"grid={row['nx']:4d}x{row['ny']:<4d} h={row['h']:.4e} "
            f"dt={row['dt']:.4e} steps={row['steps']:4d} "
            f"eta={row['eta_l2']:.4e} u={row['u_l2']:.4e} "
            f"v={row['v_l2']:.4e} total={row['total_l2']:.4e}",
            flush=True,
        )

    write_csv(rows, DEFAULT_OUTPUT_CSV)
    plot_convergence(rows, DEFAULT_OUTPUT_PLOT)
    print(f"Saved {DEFAULT_OUTPUT_CSV}")
    print(f"Saved {DEFAULT_OUTPUT_PLOT}")


if __name__ == "__main__":
    main(parse_args().resolutions)
