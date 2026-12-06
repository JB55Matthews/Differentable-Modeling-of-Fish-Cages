"""MMS convergence benchmark for the 3D hydrostatic solver.

The analytical sources make a smooth, nonzero flow steady in the continuous
equations. Starting from that state, the same Solver3D.step used in the forward
simulation advances each grid to the same final time. The benchmark uses a
fixed time step and repeats the finest grid with half that step.

Run:
    python mms_benchmark_3d.py

Optional:
    python mms_benchmark_3d.py --resolutions 50 75 100 150
    python mms_benchmark_3d.py --dt-scale 0.5

Outputs:
    mms_3d_spatial_convergence.csv
    mms_3d_spatial_convergence.png

Non-default time-step scales append a suffix, e.g. _dt0.5.
The convergence plot is also shown interactively after it is saved.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from kernels_3d import Kernels3D
from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D
from solver_3d import Solver3D


DEFAULT_RESOLUTIONS = (50, 75, 100, 140, 200, 280, 400)
DEFAULT_OUTPUT_CSV = Path("mms_3d_spatial_convergence.csv")
DEFAULT_OUTPUT_PLOT = Path("mms_3d_spatial_convergence.png")
ERROR_KEYS = ("eta_l2", "u_l2", "v_l2", "total_l2")

# On older JAX releases this context manager lives in jax.experimental.
enable_x64 = getattr(jax, "enable_x64", None)
if enable_x64 is None:
    from jax.experimental import enable_x64


@dataclass(frozen=True)
class MMSConfig:
    """Steady, smooth, fully wet horizontal convergence test."""

    length_x: float = 150.0
    length_y: float = 60.0
    depth: float = 5.0
    gravity: float = 9.81
    nz: int = 5
    dt: float = 0.002
    eta_amp: float = 0.25
    u_amp: float = 0.25
    v_amp: float = -0.20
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


def timestep(cfg: MMSConfig):
    if not np.isfinite(cfg.dt) or cfg.dt <= 0.0:
        raise ValueError("The MMS timestep must be finite and positive.")
    n_steps = max(1, int(np.ceil(cfg.final_time / cfg.dt)))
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


def manufactured_values(x, y, cfg: MMSConfig):
    """Exact steady eta/u/v and spatial derivatives at horizontal points."""
    pi = jnp.pi
    kx1 = pi / cfg.length_x
    ky1 = pi / cfg.length_y
    kx2 = 2.0 * pi / cfg.length_x
    ky2 = 2.0 * pi / cfg.length_y
    sin_x1 = jnp.sin(kx1 * x)
    sin_y1 = jnp.sin(ky1 * y)
    sin_x2 = jnp.sin(kx2 * x)
    cos_x2 = jnp.cos(kx2 * x)
    sin_y2 = jnp.sin(ky2 * y)
    cos_y2 = jnp.cos(ky2 * y)

    eta = cfg.eta_amp * sin_x1**2 * sin_y1**2
    eta_x = cfg.eta_amp * kx1 * sin_x2 * sin_y1**2
    eta_y = cfg.eta_amp * ky1 * sin_x1**2 * sin_y2

    u = cfg.u_amp * sin_x1**2 * sin_y2
    u_x = cfg.u_amp * kx1 * sin_x2 * sin_y2
    u_y = cfg.u_amp * sin_x1**2 * ky2 * cos_y2

    v = cfg.v_amp * sin_x2 * sin_y1**2
    v_x = cfg.v_amp * kx2 * cos_x2 * sin_y1**2
    v_y = cfg.v_amp * sin_x2 * ky1 * sin_y2

    return {
        "eta": eta, "eta_x": eta_x, "eta_y": eta_y,
        "u": u, "u_x": u_x, "u_y": u_y,
        "v": v, "v_x": v_x, "v_y": v_y,
    }


def exact_state(params: SimParams3D, cfg: MMSConfig) -> SimState3D:
    x_c, y_c = cell_center_coords(params)
    x_u, y_u = u_face_coords(params)
    x_v, y_v = v_face_coords(params)

    eta = manufactured_values(x_c, y_c, cfg)["eta"]
    u_2d = manufactured_values(x_u, y_u, cfg)["u"]
    v_2d = manufactured_values(x_v, y_v, cfg)["v"]

    u = jnp.broadcast_to(u_2d[None, :, :], (params.nz, params.ny, params.nx + 1))
    v = jnp.broadcast_to(v_2d[None, :, :], (params.nz, params.ny + 1, params.nx))
    h = jnp.ones((params.ny, params.nx)) * cfg.depth
    omega = jnp.zeros((params.nz + 1, params.ny, params.nx))
    is_wet = jnp.ones((params.ny, params.nx))

    state = SimState3D(eta=eta, u=u, v=v, omega=omega, h=h, is_wet=is_wet)
    return apply_wall_boundaries(state)


def manufactured_sources(params: SimParams3D, cfg: MMSConfig):
    """Strong-form MMS source terms for the hydrostatic shallow-water system.

    The benchmark uses a depth-uniform velocity profile, so vertical advection
    and vertical diffusion vanish for the exact solution.
    """
    x_c, y_c = cell_center_coords(params)
    c = manufactured_values(x_c, y_c, cfg)
    depth = cfg.depth + c["eta"]

    eta_source = (
        c["u_x"] * depth + c["u"] * c["eta_x"]
        + c["v_y"] * depth + c["v"] * c["eta_y"]
    )

    x_u, y_u = u_face_coords(params)
    uvals = manufactured_values(x_u, y_u, cfg)
    u_source_2d = (
        uvals["u"] * uvals["u_x"]
        + uvals["v"] * uvals["u_y"]
        + cfg.gravity * uvals["eta_x"]
    )

    x_v, y_v = v_face_coords(params)
    vvals = manufactured_values(x_v, y_v, cfg)
    v_source_2d = (
        vvals["u"] * vvals["v_x"]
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


class _ManufacturedKernels(Kernels3D):
    """Add the steady analytical sources to the production kernels."""

    def __init__(self, sources):
        self.eta_source, self.u_source, self.v_source = sources

    def pressure_gradient(self, state: SimState3D, params: SimParams3D):
        # This hook supplies the additive momentum forcing before the velocity update.
        pg_u, pg_v = super().pressure_gradient(state, params)
        return pg_u + self.u_source, pg_v + self.v_source

    def update_free_surface(self, state: SimState3D, params: SimParams3D) -> SimState3D:
        state = super().update_free_surface(state, params)
        return state.replace(eta=state.eta + params.dt * self.eta_source)


def advance_to_final(initial, sources, params, n_steps):
    solver = Solver3D(params)
    solver.kernels = _ManufacturedKernels(sources)

    @jax.jit
    def advance(state):
        def body(_, carry):
            carry = solver.step(carry)
            # The manufactured equations are depth-uniform; sigma transport is not tested.
            return carry.replace(omega=jnp.zeros_like(carry.omega))

        return jax.lax.fori_loop(0, n_steps, body, state)

    return advance(initial)


def l2_rms_error(actual, exact):
    return jnp.sqrt(jnp.mean((actual - exact) ** 2))


def state_errors(actual: SimState3D, exact: SimState3D):
    eta_err = l2_rms_error(actual.eta, exact.eta)
    u_err = l2_rms_error(actual.u, exact.u)
    v_err = l2_rms_error(actual.v, exact.v)
    total = jnp.sqrt((eta_err**2 + u_err**2 + v_err**2) / 3.0)
    return eta_err, u_err, v_err, total


@enable_x64(True)
def run_resolution(nx: int, cfg: MMSConfig, *, check_timestep=False):
    nx, ny = shape_for_resolution(nx, cfg)
    dx = cfg.length_x / nx
    dy = cfg.length_y / ny
    dt, n_steps = timestep(cfg)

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
    exact = exact_state(params, cfg)
    sources = manufactured_sources(params, cfg)
    final = advance_to_final(exact, sources, params, n_steps)
    errors = tuple(float(error) for error in state_errors(final, exact))
    if not np.all(np.isfinite(errors)):
        raise FloatingPointError(f"Non-finite MMS errors on the {nx}x{ny} grid.")

    dt_check = ("", "", "", "")
    if check_timestep:
        finer_time = advance_to_final(exact, sources, params.replace(dt=dt / 2), 2 * n_steps)
        differences = state_errors(final, finer_time)
        dt_check = tuple(
            float(diff) / error if error > 0.0 else float("nan")
            for diff, error in zip(differences, errors)
        )

    return {
        "nx": nx,
        "ny": ny,
        "nz": cfg.nz,
        "h": max(dx, dy),
        "dt": dt,
        "steps": n_steps,
        **dict(zip(ERROR_KEYS, errors)),
        **{f"{key}_dt_check": value for key, value in zip(ERROR_KEYS, dt_check)},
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

    ax.set_xlabel("Grid spacing h (m)")
    ax.set_ylabel("L2 RMS error")
    ax.set_title("Horizontal Spatial Convergence (MMS)")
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
    parser.add_argument(
        "--dt-scale",
        type=float,
        default=1.0,
        help="multiplier for the fixed benchmark timestep",
    )
    args = parser.parse_args()
    if len(args.resolutions) < 2:
        parser.error("provide at least two resolutions for a convergence fit")
    if not np.isfinite(args.dt_scale) or args.dt_scale <= 0:
        parser.error("--dt-scale must be finite and positive")
    return args


def main(resolutions=DEFAULT_RESOLUTIONS, dt_scale=1.0):
    resolutions = sorted(set(resolutions))
    if len(resolutions) < 2:
        raise ValueError("Provide at least two distinct grid resolutions.")
    cfg = replace(MMSConfig(), dt=MMSConfig.dt * dt_scale)
    suffix = "" if dt_scale == 1.0 else f"_dt{dt_scale:g}"
    csv_path = DEFAULT_OUTPUT_CSV.with_stem(DEFAULT_OUTPUT_CSV.stem + suffix)
    plot_path = DEFAULT_OUTPUT_PLOT.with_stem(DEFAULT_OUTPUT_PLOT.stem + suffix)

    rows = []
    print(
        f"Steady horizontal MMS (float64): domain={cfg.length_x:g}m x {cfg.length_y:g}m, "
        f"nz={cfg.nz}, H0={cfg.depth:g}m, dt={timestep(cfg)[0]:g}s on every grid"
    )
    for n in resolutions:
        row = run_resolution(nx=n, cfg=cfg, check_timestep=n == resolutions[-1])
        for key in ERROR_KEYS:
            previous = rows[-1] if rows else None
            row[f"{key}_order"] = (
                convergence_slope([previous["h"], row["h"]], [previous[key], row[key]])
                if previous is not None
                else ""
            )
        rows.append(row)
        print(
            f"grid={row['nx']:4d}x{row['ny']:<4d} h={row['h']:.4e} "
            f"dt={row['dt']:.4e} steps={row['steps']:4d} "
            f"eta={row['eta_l2']:.4e} u={row['u_l2']:.4e} "
            f"v={row['v_l2']:.4e} total={row['total_l2']:.4e}",
            flush=True,
        )
        if len(rows) > 1:
            orders = ", ".join(
                f"{field}={row[f'{key}_order']:.2f}"
                for field, key in zip(("eta", "u", "v", "combined"), ERROR_KEYS)
            )
            print(f"  order from previous grid: {orders}", flush=True)

    changes = [rows[-1][f"{key}_dt_check"] for key in ERROR_KEYS]
    print(
        "Finest grid, halving dt: RMS solution change as a fraction of the MMS error "
        + ", ".join(
            f"{field}={change:.2%}"
            for field, change in zip(("eta", "u", "v", "combined"), changes)
        ),
        flush=True,
    )
    if not all(0 <= change <= 0.1 for change in changes[:3]):
        print("Warning: time-step sensitivity exceeds 10% for at least one field.")

    write_csv(rows, csv_path)
    plot_convergence(rows, plot_path)
    print(f"Saved {csv_path}")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    args = parse_args()
    main(args.resolutions, args.dt_scale)
