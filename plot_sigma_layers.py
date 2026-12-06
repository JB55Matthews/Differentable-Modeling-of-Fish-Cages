"""Draw the sigma layers over the two seabeds used in the fish-cage examples."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from breakwater_setup import build_bathymetry, create_params
from mooring_optimization_bathymetry import build_mooring_optimization_bathymetry


def _section_depth(depth, params, y, x_centres, x_edges):
    # Sample the same physical y in both domains, between rows if needed.
    row = np.clip(y / params.dy - 0.5, 0.0, params.ny - 1)
    lower = int(row)
    upper = min(lower + 1, params.ny - 1)
    fraction = row - lower
    profile = (1.0 - fraction) * depth[lower] + fraction * depth[upper]
    return np.interp(x_edges, x_centres, profile)


def plot_sigma_layers(output_dir=".", *, case=None, y=None, show=True):
    """Save a forward or optimization section, or both when case is omitted."""
    params = create_params()
    domain_y = params.ny * params.dy
    y = domain_y / 2 if y is None else float(y)
    if not 0.0 <= y <= domain_y:
        raise ValueError(f"y must be between 0 and {domain_y:g} m.")

    x_centres = (np.arange(params.nx) + 0.5) * params.dx
    x_edges = np.arange(params.nx + 1) * params.dx
    cases = {
        "forward": ("sigma_layers_forward.png", build_bathymetry()),
        "optimization": (
            "sigma_layers_optimization.png",
            build_mooring_optimization_bathymetry(params),
        ),
    }
    if case is not None and case not in cases:
        raise ValueError("case must be 'forward', 'optimization', or None.")
    depths = {
        name: _section_depth(np.asarray(bathy), params, y, x_centres, x_edges)
        for name, (_, bathy) in cases.items()
    }
    max_depth = max(depth.max() for depth in depths.values())
    bottom, top = -1.1 * max_depth, 0.12 * max_depth
    sigma = -np.arange(params.nz + 1) / params.nz

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in cases if case is None else (case,):
        filename, _ = cases[name]
        depth = depths[name]
        # z = eta + sigma * (h + eta); use eta = 0 to show the grid at rest.
        interfaces = sigma[:, None] * depth[None, :]
        seabed = interfaces[-1]
        fig, ax = plt.subplots(figsize=(6.5, 5.0), constrained_layout=True)
        ax.fill_between(x_edges, bottom, seabed, color="#e9ded1")
        ax.fill_between(x_edges, seabed, interfaces[0], color="#ebf4f7")
        for k, elevation in enumerate(interfaces[1:-1], start=1):
            ax.plot(
                x_edges, elevation, color="#53798d", linewidth=0.8,
                label="Layer interfaces" if k == 1 else None,
            )
        ax.plot(
            x_edges, interfaces[0], color="#173f55", linewidth=1.6,
            label=r"Still-water surface ($\sigma=0$)",
        )
        ax.plot(
            x_edges, seabed, color="#624731", linewidth=1.6,
            label=r"Seabed ($\sigma=-1$)",
        )
        ax.set(
            title="Sigma layer representation",
            xlabel="x (m)",
            ylabel="Elevation z (m)",
            xlim=(x_edges[0], x_edges[-1]),
            ylim=(bottom, top),
        )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.15),
            ncol=3, fontsize=9, frameon=False,
        )

        path = output_dir / filename
        fig.savefig(path, dpi=300)
        paths.append(path)
        if show:
            plt.show(block=True)
        plt.close(fig)
    return tuple(paths)


if __name__ == "__main__":
    for path in plot_sigma_layers():
        print(f"Saved {path}")
