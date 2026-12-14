"""Isolate the vertical diffusion stencil and measure its sigma-grid error."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from breakwater_setup import create_params
from kernel_diffusion_3d import DiffusionKernels3D
from mooring_optimization_bathymetry import build_mooring_optimization_bathymetry
from sim_state_3d import SimState3D


LAYER_COUNTS = (3, 6, 12, 24)
DEFAULT_PLOT = "sigma_diffusion_refinement.png"

enable_x64 = getattr(jax, "enable_x64", None)
if enable_x64 is None:
    from jax.experimental import enable_x64


def _diffusion_case(params, depth, depth_at_u):
    sigma = np.linspace(0.0, -1.0, params.nz + 1)
    centres = 0.5 * (sigma[:-1] + sigma[1:])
    # The velocity profile varies only with sigma. Its zero shear at both
    # boundaries matches the kernel's edge padding.
    shear = 0.45 * np.cos(np.pi * centres)
    state = SimState3D.create(params.nx, params.ny, params.nz).replace(
        h=jnp.asarray(depth[None, :]),
        u=jnp.broadcast_to(
            jnp.asarray(0.65 + shear)[:, None, None],
            (params.nz, params.ny, params.nx + 1),
        ),
    )
    diffusion_u, _ = DiffusionKernels3D().vertical_diffusion(state, params)
    computed = np.asarray(diffusion_u[:, 0, :])
    exact = -params.nu_v * np.pi**2 * shear[:, None] / depth_at_u[None, :]**2
    error = computed - exact
    relative_rms = np.sqrt(np.mean(error**2) / np.mean(exact**2))
    return sigma, computed, relative_rms


def _draw_section(axis, x_edges, z, floor):
    # Match the palette and outlines in plot_sigma_layers.py.
    axis.fill_between(x_edges, floor, z[-1], color="#e9ded1")
    for interface in z[1:-1]:
        axis.plot(x_edges, interface, color="#53798d", linewidth=0.6, alpha=0.6)
    axis.plot(x_edges, z[0], color="#173f55", linewidth=1.6)
    axis.plot(x_edges, z[-1], color="#624731", linewidth=1.6)


@enable_x64(True)
def plot_vertical_diffusion_refinement(path=DEFAULT_PLOT, *, show=True):
    """Plot vertical diffusion on four sigma grids and return the RMS errors.

    Hold the free surface at rest and sample the same cosine velocity profile
    on each grid. Compare the kernel output with its analytic derivative at
    the layer centres. No other terms or timesteps enter this comparison.
    """
    params = create_params()
    y = params.ny * params.dy / 2
    bathymetry = np.asarray(build_mooring_optimization_bathymetry(params))
    # Interpolate to the domain centre between rows for an even-sized y grid.
    depth = bathymetry[(params.ny - 1) // 2 : params.ny // 2 + 1].mean(axis=0)
    x_faces = np.arange(params.nx + 1) * params.dx
    x_centres = 0.5 * (x_faces[:-1] + x_faces[1:])
    depth_at_u = np.interp(x_faces, x_centres, depth)
    # The plot uses cells spanning the dual grid around the velocity faces.
    x_edges = np.r_[x_faces[0], x_centres, x_faces[-1]]
    depth_edges = np.interp(x_edges, x_centres, depth)

    cases = [
        _diffusion_case(params.replace(ny=1, nz=nz), depth, depth_at_u)
        for nz in LAYER_COUNTS
    ]
    limit = 1e3 * max(np.max(np.abs(computed)) for _, computed, _ in cases)
    diffusion_scale = Normalize(vmin=-limit, vmax=limit)
    floor, ceiling = -1.1 * depth.max(), 0.12 * depth.max()

    fig, axes = plt.subplots(
        1, len(LAYER_COUNTS), figsize=(14, 3.9),
        sharex=True, sharey=True, layout="constrained",
    )
    for nz, (sigma, computed, _), axis in zip(LAYER_COUNTS, cases, axes):
        z = sigma[:, None] * depth_edges[None, :]
        mesh = axis.pcolormesh(
            np.broadcast_to(x_edges, z.shape), z, 1e3 * computed,
            shading="flat", cmap="RdBu_r", norm=diffusion_scale,
        )
        _draw_section(axis, x_edges, z, floor)
        axis.set_title(f"{nz} sigma layers")

    axes[0].set(xlim=(0, x_faces[-1]), ylim=(floor, ceiling))
    fig.colorbar(mesh, ax=axes, label=r"Vertical diffusion acceleration (mm s$^{-2}$)")
    fig.supxlabel("Distance x (m)")
    fig.supylabel("Elevation z (m)")
    fig.suptitle(f"Vertical diffusion over the optimization seabed at y = {y:g} m")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    if show:
        plt.show(block=True)
    plt.close(fig)
    return path, {nz: case[2] for nz, case in zip(LAYER_COUNTS, cases)}


if __name__ == "__main__":
    path, errors = plot_vertical_diffusion_refinement()
    for nz, error in errors.items():
        print(f"{nz:2d} sigma layers: relative RMS error = {100 * error:.3f}%")
    print(f"Saved {path}")
