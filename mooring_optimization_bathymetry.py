"""Optimization-only irregular seabed and its preview.

The reference simulation keeps using ``breakwater_setup.build_bathymetry``.
This module supplies a separate, deterministic seabed for the mooring-placement
experiment so changing the optimization terrain cannot alter normal runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from breakwater_setup import create_params
from sim_params_3d import SimParams3D


DEFAULT_BATHYMETRY_PLOT = Path("mooring_optimization_bathymetry.png")


@dataclass(frozen=True)
class SeabedFeature:
    """One smooth mound or depression positioned by domain fractions."""

    x_fraction: float
    y_fraction: float
    depth_change: float
    sigma_x_fraction: float
    sigma_y_fraction: float

    def __post_init__(self):
        if not 0.0 <= self.x_fraction <= 1.0:
            raise ValueError("x_fraction must lie in [0, 1].")
        if not 0.0 <= self.y_fraction <= 1.0:
            raise ValueError("y_fraction must lie in [0, 1].")
        if self.sigma_x_fraction <= 0.0 or self.sigma_y_fraction <= 0.0:
            raise ValueError("Seabed feature widths must be positive.")


DEFAULT_SEABED_FEATURES = (
    SeabedFeature(0.29, 0.24, -2.8, 0.075, 0.15),
    SeabedFeature(0.43, 0.72, 2.7, 0.090, 0.17),
    SeabedFeature(0.58, 0.45, -2.4, 0.065, 0.14),
    SeabedFeature(0.72, 0.20, 2.4, 0.075, 0.13),
    SeabedFeature(0.82, 0.73, -2.2, 0.060, 0.15),
    SeabedFeature(0.20, 0.63, 1.5, 0.065, 0.12),
)


@dataclass(frozen=True)
class MooringOptimizationBathymetryConfig:
    """Shape controls for the terrain used only by placement optimization."""

    mean_depth: float = 12.0
    minimum_depth: float = 8.5
    maximum_depth: float = 15.5
    features: tuple[SeabedFeature, ...] = DEFAULT_SEABED_FEATURES

    def __post_init__(self):
        if self.mean_depth <= 0.0:
            raise ValueError("mean_depth must be positive.")
        if self.minimum_depth <= 0.0:
            raise ValueError("minimum_depth must be positive.")
        if not self.minimum_depth < self.mean_depth < self.maximum_depth:
            raise ValueError(
                "mean_depth must lie strictly between minimum_depth and maximum_depth."
            )
        if not self.features:
            raise ValueError("At least one seabed feature is required.")


def build_mooring_optimization_bathymetry(
    params: SimParams3D | None = None,
    config: MooringOptimizationBathymetryConfig | None = None,
):
    """Return a smooth 2D depth field reserved for the optimization study."""
    params = params or create_params()
    config = config or MooringOptimizationBathymetryConfig()
    domain_x = params.nx * params.dx
    domain_y = params.ny * params.dy
    x = (jnp.arange(params.nx) + 0.5) * params.dx
    y = (jnp.arange(params.ny) + 0.5) * params.dy
    x_grid, y_grid = jnp.meshgrid(x, y)
    depth = jnp.full((params.ny, params.nx), config.mean_depth)

    for feature in config.features:
        center_x = feature.x_fraction * domain_x
        center_y = feature.y_fraction * domain_y
        sigma_x = feature.sigma_x_fraction * domain_x
        sigma_y = feature.sigma_y_fraction * domain_y
        exponent = -0.5 * (
            ((x_grid - center_x) / sigma_x) ** 2
            + ((y_grid - center_y) / sigma_y) ** 2
        )
        depth = depth + feature.depth_change * jnp.exp(exponent)

    return jnp.clip(depth, config.minimum_depth, config.maximum_depth)


def plot_mooring_optimization_bathymetry(
    params: SimParams3D | None = None,
    config: MooringOptimizationBathymetryConfig | None = None,
    path: str | Path = DEFAULT_BATHYMETRY_PLOT,
    show: bool = True,
):
    """Show and save plan and 3D views before an optimization is run."""
    params = params or create_params()
    config = config or MooringOptimizationBathymetryConfig()
    depth = np.asarray(build_mooring_optimization_bathymetry(params, config))
    domain_x = params.nx * params.dx
    domain_y = params.ny * params.dy
    x = (np.arange(params.nx) + 0.5) * params.dx
    y = (np.arange(params.ny) + 0.5) * params.dy
    x_grid, y_grid = np.meshgrid(x, y)

    fig = plt.figure(figsize=(14, 5.5))
    plan = fig.add_subplot(1, 2, 1)
    image = plan.contourf(
        x_grid,
        y_grid,
        depth,
        levels=24,
        cmap="viridis_r",
    )
    plan.contour(x_grid, y_grid, depth, levels=12, colors="black", linewidths=0.3)
    plan.set_aspect("equal", adjustable="box")
    plan.set_xlim(0.0, domain_x)
    plan.set_ylim(0.0, domain_y)
    plan.set_xlabel("x (m)")
    plan.set_ylabel("y (m)")
    plan.set_title("Optimization seabed depth")
    colorbar = fig.colorbar(image, ax=plan)
    colorbar.set_label("Water depth (m)")

    surface = fig.add_subplot(1, 2, 2, projection="3d")
    stride_x = max(1, params.nx // 100)
    stride_y = max(1, params.ny // 60)
    surface.plot_surface(
        x_grid[::stride_y, ::stride_x],
        y_grid[::stride_y, ::stride_x],
        -depth[::stride_y, ::stride_x],
        cmap="terrain",
        linewidth=0.0,
        antialiased=True,
    )
    surface.set_xlabel("x (m)")
    surface.set_ylabel("y (m)")
    surface.set_zlabel("Seabed elevation z (m)")
    surface.set_title("Smooth mounds and depressions")
    surface.view_init(elev=28.0, azim=-125.0)

    fig.suptitle(
        f"Mooring optimization bathymetry: {depth.min():.2f}--{depth.max():.2f} m"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    if show:
        plt.show(block=True)
    plt.close(fig)
    return fig, depth

