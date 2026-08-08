import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from breakwater_config import BreakwaterConfig
from breakwater_setup import build_bathymetry


class BreakwaterVisualizer3D:
    """Plotting utilities for breakwater optimization and forward runs."""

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

    def visualize_3d_results(self, snapshots, params):
        n_snaps = len(snapshots)
        if n_snaps == 0:
            print("No snapshots to visualize.")
            return

        h_bathy = np.array(build_bathymetry())
        x = np.arange(BreakwaterConfig.NX) * BreakwaterConfig.DX
        nz = params.nz
        y_slice = BreakwaterConfig.NY // 2

        def plot_xsection(ax, snap):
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

            vmax = max(np.abs(u_xz).max(), 0.01)
            im = ax.pcolormesh(
                x_mesh,
                z_edges,
                u_xz,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                shading="flat",
            )
            ax.fill_between(x, -h_bathy[y_slice, :], -BreakwaterConfig.H0 - 1, color="sienna", alpha=0.7)
            ax.plot(x, eta_slice, "k-", lw=1.5)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("z (m)")
            ax.set_ylim(-BreakwaterConfig.H0 - 0.5, 2)
            return im

        n_show = min(6, n_snaps)
        indices = np.linspace(0, n_snaps - 1, n_show, dtype=int)
        fig1, axes1 = plt.subplots(2, 3, figsize=(18, 10))
        fig1.suptitle("Velocity cross-section at y=NY/2", fontsize=14)

        for idx, t_idx in enumerate(indices):
            ax = axes1.flat[idx]
            im = plot_xsection(ax, snapshots[t_idx])
            ax.set_title(f"Step {snapshots[t_idx]['step']}")
            plt.colorbar(im, ax=ax, label="u (m/s)")

        for idx in range(n_show, 6):
            axes1.flat[idx].set_visible(False)

        plt.tight_layout()
        plt.savefig("sim3d_vertical_xsection.png", dpi=150)
        plt.show()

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
            ax.fill_between(x, -h_slice, -BreakwaterConfig.H0 - 1, color="sienna", alpha=0.7)
            ax.plot(x, eta_slice, "k-", lw=1)
            ax.set_title(f"t = {snap['step'] * BreakwaterConfig.DT:.1f} s", fontsize=9)
            ax.set_ylim(-BreakwaterConfig.H0 - 0.5, 2)

        for idx in range(n_frames, rows * 4):
            row, col = divmod(idx, 4)
            axes2[row, col].set_visible(False)

        plt.tight_layout()
        plt.savefig("sim3d_time_evolution.png", dpi=150)
        plt.show()


def plot_optimization_results(history, base_state):
    return BreakwaterVisualizer3D().plot_optimization_results(history, base_state)


def visualize_3d_results(snapshots, params):
    return BreakwaterVisualizer3D().visualize_3d_results(snapshots, params)
