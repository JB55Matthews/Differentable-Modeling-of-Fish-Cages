import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from breakwater_config import BreakwaterConfig
from breakwater_setup import build_bathymetry
from fish_farm_diagnostics_visualization import plot_cage_diagnostics
from fish_farm_dynamics_visualization import FishCageDynamicsVisualizer


class BreakwaterVisualizer3D:
    """Plotting utilities for breakwater optimization and forward runs."""

    def plot_coupled_evolution(
        self,
        snapshots,
        params,
        save_path="sim3d_time_evolution.png",
        show=True,
        *,
        frame_times=None,
    ):
        """Plot four matched water and cage states at the nearest saved times.

        Use None for the final entry in frame_times to show the last snapshot.
        """
        cage_snapshots = [
            snapshot for snapshot in snapshots
            if "cage_positions" in snapshot
        ]
        if not cage_snapshots:
            raise ValueError("Snapshots do not contain moving-cage positions.")
        if len(cage_snapshots) < 4:
            raise ValueError(
                "At least four saved cage snapshots are required for the 2x4 figure."
            )

        if frame_times is None:
            frame_indices = np.rint(
                np.linspace(0, len(cage_snapshots) - 1, 4)
            ).astype(int)
        else:
            if len(frame_times) != 4:
                raise ValueError("Provide four frame times for the 2x4 figure.")
            saved_times = np.asarray([snapshot["time"] for snapshot in cage_snapshots])
            targets = np.asarray([
                saved_times[-1] if time is None else time for time in frame_times
            ], dtype=float)
            if not np.all(np.isfinite(targets)):
                raise ValueError("Frame times must be finite.")
            frame_indices = np.argmin(
                np.abs(saved_times[None, :] - targets[:, None]), axis=1
            )
            if np.any(np.diff(frame_indices) <= 0):
                raise ValueError("Frame times must select four distinct snapshots in order.")
        selected = [cage_snapshots[index] for index in frame_indices]
        h_bathy = np.asarray(build_bathymetry())
        y_slice = params.ny // 2
        x_centres = (np.arange(params.nx) + 0.5) * params.dx
        x_edges = np.arange(params.nx + 1) * params.dx
        sigma_edges = -np.arange(params.nz + 1) / params.nz
        cage_visualizer = FishCageDynamicsVisualizer()

        figure = plt.figure(
            figsize=(20, 10),
            constrained_layout=True,
        )
        grid = figure.add_gridspec(2, 4, height_ratios=(1.0, 1.15))
        flow_axes = [figure.add_subplot(grid[0, column]) for column in range(4)]
        cage_axes = [
            figure.add_subplot(grid[1, column], projection="3d")
            for column in range(4)
        ]

        color_mesh = None
        for column, snapshot in enumerate(selected):
            flow_axis = flow_axes[column]
            u_xz = 0.5 * (
                snapshot["u_all"][:, y_slice, :-1]
                + snapshot["u_all"][:, y_slice, 1:]
            )
            eta_slice = snapshot["eta"][y_slice, :]
            h_slice = h_bathy[y_slice, :]
            total_depth = np.maximum(h_slice + eta_slice, 0.01)
            depth_edges = np.interp(x_edges, x_centres, total_depth)
            eta_edges = np.interp(x_edges, x_centres, eta_slice)
            z_edges = (
                eta_edges[None, :]
                + sigma_edges[:, None] * depth_edges[None, :]
            )
            x_mesh = np.broadcast_to(x_edges[None, :], z_edges.shape)

            color_mesh = flow_axis.pcolormesh(
                x_mesh,
                z_edges,
                u_xz,
                cmap="RdBu_r",
                vmin=-2.0,
                vmax=2.0,
                shading="flat",
            )
            cage_visualizer.draw_snapshot_xsection(
                flow_axis,
                snapshot,
                show_initial=False,
            )
            flow_axis.fill_between(
                x_centres,
                -h_slice,
                -np.max(h_slice) - 1.0,
                color="sienna",
                alpha=0.7,
            )
            flow_axis.plot(x_centres, eta_slice, color="black", linewidth=1.0)
            flow_axis.set_xlim(0.0, params.nx * params.dx)
            flow_axis.set_ylim(-np.max(h_slice) - 0.5, 2.0)
            flow_axis.set_title(f"t = {snapshot['time']:.1f} s")
            flow_axis.set_xlabel("x (m)")
            if column == 0:
                flow_axis.set_ylabel("z (m)")

            cage_axis = cage_axes[column]
            cage_visualizer.draw_snapshot_3d(
                cage_axis,
                snapshot,
                show_initial=True,
            )
            cage_axis.set_title(f"Cage at t = {snapshot['time']:.1f} s")

        figure.colorbar(
            color_mesh,
            ax=flow_axes,
            label="u velocity (m/s)",
            shrink=0.82,
            pad=0.015,
        )
        figure.suptitle("Flow evolution and corresponding cage deformation")

        if save_path:
            figure.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved: {save_path}")
        if show:
            plt.show()
        else:
            plt.close(figure)
        return figure

    def plot_optimization_results(self, history, base_state):
        fig = plt.figure(figsize=(15, 8))
        gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1])

        final_h_added = history["h_added"][-1]

        ax_topo = fig.add_subplot(gs[0, 0])
        ax_topo.set_title("Final topography (elevation)")
        im1 = ax_topo.imshow(
            -np.array(base_state.h) + final_h_added,
            cmap="terrain",
            origin="lower",
            vmin=-6,
            vmax=2,
            aspect="auto",
        )
        ax_topo.axvline(BreakwaterConfig.BUILD_START_X, color="white", linestyle=":", label="Build zone")
        ax_topo.axvline(BreakwaterConfig.BUILD_END_X, color="white", linestyle=":")
        facility_patch = patches.Rectangle(
            (BreakwaterConfig.FACILITY_X_START, BreakwaterConfig.FACILITY_Y_START),
            BreakwaterConfig.FACILITY_X_END - BreakwaterConfig.FACILITY_X_START,
            BreakwaterConfig.FACILITY_Y_END - BreakwaterConfig.FACILITY_Y_START,
            linewidth=2,
            edgecolor="blue",
            facecolor="none",
            hatch="//",
            label="Facility",
        )
        ax_topo.add_patch(facility_patch)
        ax_topo.legend(loc="lower left")
        plt.colorbar(im1, ax=ax_topo, label="Elevation (m)")

        ax_mat = fig.add_subplot(gs[0, 1])
        ax_mat.set_title("Added material")
        im2 = ax_mat.imshow(
            final_h_added,
            cmap="Blues",
            origin="lower",
            vmin=0,
            vmax=BreakwaterConfig.MAX_HEIGHT,
            aspect="auto",
        )
        plt.colorbar(im2, ax=ax_mat, label="Added height (m)")

        ax_loss = fig.add_subplot(gs[1, 0])
        ax_loss.semilogy(history["impact"], "k-", lw=2)
        ax_loss.set_title("Wave impact on facility zone")
        ax_loss.set_xlabel("Iteration")
        ax_loss.set_ylabel("Cumulative eta^2 energy")
        ax_loss.grid(True, alpha=0.3)

        ax_vol = fig.add_subplot(gs[1, 1])
        ax_vol.plot(history["volume"], "b-", lw=2)
        ax_vol.axhline(BreakwaterConfig.TARGET_VOLUME, color="r", linestyle="--", label="Target volume")
        ax_vol.set_title("Material volume")
        ax_vol.set_xlabel("Iteration")
        ax_vol.set_ylabel("Volume (m^3)")
        ax_vol.legend()
        ax_vol.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("optimization_3d_results.png", dpi=150)
        plt.show()
        print("Saved: optimization_3d_results.png")

    def visualize_3d_results(self, snapshots, params, *, frame_times=None):
        n_snaps = len(snapshots)
        if n_snaps == 0:
            print("No snapshots to visualize.")
            return

        if "cage_positions" in snapshots[-1]:
            evolution_figure = self.plot_coupled_evolution(
                snapshots,
                params,
                frame_times=frame_times,
            )
            diagnostics_figure = None
            if "cage_diagnostic_times" in snapshots[-1]:
                diagnostics_figure = plot_cage_diagnostics(snapshots)
            return evolution_figure, diagnostics_figure

        h_bathy = np.array(build_bathymetry())
        x = np.arange(BreakwaterConfig.NX) * BreakwaterConfig.DX
        nz = params.nz
        y_slice = BreakwaterConfig.NY // 2
        cage_visualizer = FishCageDynamicsVisualizer()

        n_frames = min(n_snaps, 12)
        frame_indices = np.linspace(0, n_snaps - 1, n_frames, dtype=int)
        rows = (n_frames + 3) // 4
        fig2, axes2 = plt.subplots(rows, 4, figsize=(20, 4 * rows))
        fig2.suptitle("Time evolution - u-velocity cross-section at y=NY/2", fontsize=14)
        if rows == 1:
            axes2 = axes2[None, :]

        for idx, t_idx in enumerate(frame_indices):
            row, col = divmod(idx, 4)
            ax = axes2[row, col]
            snap = snapshots[t_idx]
            u_xz = snap["u_all"][:, y_slice, :-1]
            eta_slice = snap["eta"][y_slice, :]
            h_slice = h_bathy[y_slice, :]
            D_slice = np.maximum(h_slice + eta_slice, 0.01)

            sigma_edges = -np.arange(nz + 1) / nz
            x_cell_edges = np.concatenate([x - BreakwaterConfig.DX / 2, [x[-1] + BreakwaterConfig.DX / 2]])
            D_edges = np.interp(x_cell_edges, x, D_slice)
            eta_edges = np.interp(x_cell_edges, x, eta_slice)
            z_edges = eta_edges[None, :] + sigma_edges[:, None] * D_edges[None, :]
            x_mesh = np.broadcast_to(x_cell_edges[None, :], z_edges.shape)

            vmax = 2.0
            ax.pcolormesh(
                x_mesh,
                z_edges,
                u_xz,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                shading="flat",
            )
            if "cage_positions" in snap:
                cage_visualizer.draw_snapshot_xsection(
                    ax,
                    snap,
                    show_initial=(idx == n_frames - 1),
                )
            elif "farm_net_3d" in snap:
                net_xz = np.ma.masked_less_equal(snap["farm_net_3d"][:, y_slice, :], 0.0)
                ax.pcolormesh(
                    x_mesh,
                    z_edges,
                    net_xz,
                    cmap="Greens",
                    vmin=0.0,
                    vmax=1.0,
                    alpha=0.45,
                    shading="flat",
                )
            ax.fill_between(x, -h_slice, -BreakwaterConfig.H0 - 1, color="sienna", alpha=0.7)
            ax.plot(x, eta_slice, "k-", lw=1)
            ax.set_title(f"t = {snap['time']:.1f} s", fontsize=9)
            ax.set_ylim(-BreakwaterConfig.H0 - 0.5, 2)

        for idx in range(n_frames, rows * 4):
            row, col = divmod(idx, 4)
            axes2[row, col].set_visible(False)

        plt.tight_layout()
        plt.savefig("sim3d_time_evolution.png", dpi=150)
        plt.show()

        return fig2


def plot_optimization_results(history, base_state):
    return BreakwaterVisualizer3D().plot_optimization_results(history, base_state)


def visualize_3d_results(snapshots, params, *, frame_times=None):
    return BreakwaterVisualizer3D().visualize_3d_results(
        snapshots, params, frame_times=frame_times
    )
