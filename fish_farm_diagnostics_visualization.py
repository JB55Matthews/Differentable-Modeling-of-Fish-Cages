"""Plots for per-timestep fish-cage engineering diagnostics."""

import matplotlib.pyplot as plt
import numpy as np


class FishCageDiagnosticsVisualizer:
    """Plot mooring-line tension and enclosed cage volume histories."""

    def plot(
        self,
        snapshots,
        save_path="fish_cage_diagnostics.png",
        show=True,
    ):
        histories = [
            snapshot for snapshot in snapshots
            if "cage_diagnostic_times" in snapshot
        ]
        if not histories:
            raise ValueError("Snapshots do not contain cage diagnostic histories.")

        time = np.concatenate([
            snapshot["cage_diagnostic_times"] for snapshot in histories
        ])
        tensions = np.concatenate([
            snapshot["cage_mooring_tensions"] for snapshot in histories
        ])
        volume = np.concatenate([
            snapshot["cage_volume"] for snapshot in histories
        ])

        fig, (ax_tension, ax_volume) = plt.subplots(
            1,
            2,
            figsize=(14, 5),
            sharex=True,
            constrained_layout=True,
        )

        for line_index in range(tensions.shape[1]):
            ax_tension.plot(
                time,
                tensions[:, line_index],
                linewidth=1.5,
                label=f"M{line_index + 1}",
            )
        ax_tension.set_title("Mooring-line tension")
        ax_tension.set_xlabel("Simulation time (s)")
        ax_tension.set_ylabel("Tension (N)")
        ax_tension.grid(True, alpha=0.3)
        ax_tension.legend(title="Mooring line", ncol=tensions.shape[1])

        initial_volume = float(volume[0])
        ax_volume.plot(time, volume, color="#218c74", linewidth=1.8)
        ax_volume.axhline(
            initial_volume,
            color="0.35",
            linestyle="--",
            linewidth=1.0,
            label=f"Initial volume: {initial_volume:.2f} m$^3$",
        )
        ax_volume.set_title("Enclosed cage volume")
        ax_volume.set_xlabel("Simulation time (s)")
        ax_volume.set_ylabel("Volume (m$^3$)")
        ax_volume.grid(True, alpha=0.3)
        ax_volume.legend()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved: {save_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig


def plot_cage_diagnostics(
    snapshots,
    save_path="fish_cage_diagnostics.png",
    show=True,
):
    return FishCageDiagnosticsVisualizer().plot(snapshots, save_path, show)
