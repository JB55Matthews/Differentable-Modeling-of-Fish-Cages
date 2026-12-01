"""Visualization for the structural fish-cage model and its motion."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


NET_COLOR = "#218c74"
COLLAR_COLOR = "#1769aa"
SINKER_COLOR = "#d97706"
MOORING_COLOR = "#343a40"
INITIAL_COLOR = "#8a8f98"


class FishCageDynamicsVisualizer:
    """Plot the actual Lagrangian cage mesh rather than its grid mask."""

    def draw_structure_3d(self, ax, model, state=None, h=None):
        """Draw an undeformed or current cage state on an existing 3D axis."""
        if state is None:
            state = model.initial_state()
        self._draw_3d(ax, model, np.asarray(state.positions), h=h)
        return ax

    def plot_structure(
        self,
        model,
        state=None,
        h=None,
        save_path="fish_cage_structure.png",
        show=True,
    ):
        """Show net bag, flat bottom, collar, sinker, moorings, and anchors."""
        if state is None:
            state = model.initial_state()
        fig = plt.figure(figsize=(12, 6), constrained_layout=True)
        ax_3d = fig.add_subplot(1, 2, 1, projection="3d")
        ax_xz = fig.add_subplot(1, 2, 2)

        self._draw_3d(ax_3d, model, np.asarray(state.positions), h=h)
        ax_3d.set_title("Structural cage and seabed moorings")

        self._draw_xz(ax_xz, model, np.asarray(state.positions), initial=None)
        self._draw_xz_seabed(ax_xz, model, h)
        ax_xz.set_title("Side view: cylindrical wall and flat net bottom")
        ax_xz.set_xlabel("x (m)")
        ax_xz.set_ylabel("z (m)")
        ax_xz.set_aspect("equal", adjustable="datalim")
        self._add_component_legend(fig, include_initial=False)

        if save_path:
            fig.savefig(save_path, dpi=150)
            print(f"Saved: {save_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    def plot_motion(
        self,
        snapshots,
        save_path="fish_cage_motion.png",
        show=True,
    ):
        """Show deformation through time with the initial shape as a reference."""
        cage_snapshots = [snap for snap in snapshots if "cage_positions" in snap]
        if not cage_snapshots:
            raise ValueError("Snapshots do not contain moving-cage positions.")

        n_show = min(12, len(cage_snapshots))
        indices = np.linspace(0, len(cage_snapshots) - 1, n_show, dtype=int)
        columns = min(4, n_show)
        rows = (n_show + columns - 1) // columns
        fig = plt.figure(
            figsize=(5 * columns, 4.5 * rows),
            constrained_layout=True,
        )
        initial = cage_snapshots[0]["cage_initial_positions"]

        for plot_index, snapshot_index in enumerate(indices):
            snapshot = cage_snapshots[snapshot_index]
            ax = fig.add_subplot(rows, columns, plot_index + 1, projection="3d")
            self._draw_snapshot_3d(ax, snapshot, initial)
            ax.set_title(f"t = {snapshot['time']:.2f} s")

        fig.suptitle("Cage deformation through time")
        self._add_component_legend(fig, include_initial=True)
        if save_path:
            fig.savefig(save_path, dpi=150)
            print(f"Saved: {save_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    def draw_snapshot_xsection(self, ax, snapshot, show_initial=False):
        """Overlay the structural cage and its mooring lines on a solver slice."""
        if "cage_positions" not in snapshot:
            return
        positions = np.asarray(snapshot["cage_positions"])
        initial = (
            np.asarray(snapshot["cage_initial_positions"])
            if show_initial
            else None
        )
        self._draw_snapshot_xz(ax, snapshot, positions, initial)

    def draw_snapshot_3d(self, ax, snapshot, show_initial=True):
        """Draw one saved cage state on an existing 3D axis."""
        if "cage_positions" not in snapshot:
            raise ValueError("Snapshot does not contain moving-cage positions.")
        initial = (
            np.asarray(snapshot["cage_initial_positions"])
            if show_initial
            else None
        )
        self._draw_snapshot_3d(ax, snapshot, initial)
        return ax

    def _draw_3d(self, ax, model, positions, h=None):
        topology = model.topology
        self._draw_net_surface(ax, positions, topology.triangles)
        self._draw_structural_rings(
            ax,
            positions,
            topology.ring_node_ids,
            topology.top_node_ids,
            topology.sinker_node_ids,
        )
        self._draw_moorings(
            ax,
            positions,
            topology.mooring_node_ids,
            topology.anchors,
        )
        self._draw_seabed(ax, model, h)
        self._format_3d(ax, positions, topology.anchors)

    def _draw_snapshot_3d(self, ax, snapshot, initial):
        positions = np.asarray(snapshot["cage_positions"])
        triangles = np.asarray(snapshot["cage_triangles"])
        ring_ids = np.asarray(snapshot["cage_ring_node_ids"])
        top_ids = np.asarray(snapshot["cage_top_node_ids"])
        sinker_ids = np.asarray(snapshot["cage_sinker_node_ids"])
        mooring_ids = np.asarray(snapshot["cage_mooring_node_ids"])
        anchors = np.asarray(snapshot["cage_anchors"])

        if initial is not None:
            self._draw_reference(ax, np.asarray(initial), ring_ids)
        self._draw_net_surface(ax, positions, triangles)
        self._draw_structural_rings(ax, positions, ring_ids, top_ids, sinker_ids)
        self._draw_moorings(ax, positions, mooring_ids, anchors)
        self._draw_anchor_planes(ax, anchors)
        plot_positions = (
            positions
            if initial is None
            else np.vstack([positions, initial])
        )
        self._format_3d(ax, plot_positions, anchors)

    def _draw_net_surface(self, ax, positions, triangles):
        panels = Poly3DCollection(
            positions[triangles],
            facecolor=NET_COLOR,
            edgecolor=NET_COLOR,
            linewidth=0.25,
            alpha=0.22,
        )
        ax.add_collection3d(panels)

    def _draw_structural_rings(self, ax, positions, ring_ids, top_ids, sinker_ids):
        for ring in ring_ids:
            closed = np.append(ring, ring[0])
            color = NET_COLOR
            width = 0.8
            if np.array_equal(ring, top_ids):
                color = COLLAR_COLOR
                width = 3.0
            elif np.array_equal(ring, sinker_ids):
                color = SINKER_COLOR
                width = 2.5
            ax.plot(*positions[closed].T, color=color, linewidth=width)

    def _draw_moorings(self, ax, positions, node_ids, anchors):
        for line_index, (node_id, anchor) in enumerate(zip(node_ids, anchors)):
            line = np.vstack([positions[node_id], anchor])
            ax.plot(*line.T, color=MOORING_COLOR, linewidth=1.5)
            ax.text(
                anchor[0],
                anchor[1],
                anchor[2],
                f" M{line_index + 1}",
                color=MOORING_COLOR,
                fontsize=8,
            )
        ax.scatter(
            anchors[:, 0],
            anchors[:, 1],
            anchors[:, 2],
            marker="X",
            s=45,
            color=MOORING_COLOR,
            depthshade=False,
        )

    def _draw_reference(self, ax, initial, ring_ids):
        for ring in ring_ids:
            closed = np.append(ring, ring[0])
            ax.plot(
                *initial[closed].T,
                color=INITIAL_COLOR,
                linewidth=0.8,
                linestyle="--",
                alpha=0.7,
            )

        bottom_centre = initial.shape[0] - 1
        for node_id in ring_ids[-1]:
            spoke = initial[[node_id, bottom_centre]]
            ax.plot(
                *spoke.T,
                color=INITIAL_COLOR,
                linewidth=0.6,
                linestyle="--",
                alpha=0.45,
            )

    def _draw_seabed(self, ax, model, h):
        if h is None:
            return
        h = np.asarray(h)
        all_xy = np.vstack(
            [model.initial_positions[:, :2], np.asarray(model.topology.anchors)[:, :2]]
        )
        margin = 0.1 * max(np.ptp(all_xy[:, 0]), np.ptp(all_xy[:, 1]))
        x = np.linspace(max(0.0, all_xy[:, 0].min() - margin), all_xy[:, 0].max() + margin, 20)
        y = np.linspace(max(0.0, all_xy[:, 1].min() - margin), all_xy[:, 1].max() + margin, 20)
        x_grid, y_grid = np.meshgrid(x, y)
        x_index = np.clip((x_grid / model.params.dx).astype(int), 0, model.params.nx - 1)
        y_index = np.clip((y_grid / model.params.dy).astype(int), 0, model.params.ny - 1)
        z_grid = -h[y_index, x_index]
        ax.plot_surface(x_grid, y_grid, z_grid, color="0.55", alpha=0.35, linewidth=0)
        ax.plot_surface(
            x_grid,
            y_grid,
            np.zeros_like(z_grid),
            color="#5dade2",
            alpha=0.08,
            linewidth=0,
        )

    def _draw_anchor_planes(self, ax, anchors):
        seabed = Poly3DCollection(
            [anchors],
            facecolor="0.55",
            edgecolor="0.4",
            linewidth=0.5,
            alpha=0.25,
        )
        water = anchors.copy()
        water[:, 2] = 0.0
        surface = Poly3DCollection(
            [water],
            facecolor="#5dade2",
            edgecolor="none",
            alpha=0.08,
        )
        ax.add_collection3d(seabed)
        ax.add_collection3d(surface)

    def _draw_xz(self, ax, model, positions, initial=None):
        snapshot = {
            "cage_triangles": model.topology.triangles,
            "cage_ring_node_ids": model.topology.ring_node_ids,
            "cage_top_node_ids": model.topology.top_node_ids,
            "cage_sinker_node_ids": model.topology.sinker_node_ids,
            "cage_mooring_node_ids": model.topology.mooring_node_ids,
            "cage_anchors": model.topology.anchors,
        }
        self._draw_snapshot_xz(ax, snapshot, positions, initial)

    def _draw_snapshot_xz(self, ax, snapshot, positions, initial):
        ring_ids = np.asarray(snapshot["cage_ring_node_ids"])
        top_ids = np.asarray(snapshot["cage_top_node_ids"])
        sinker_ids = np.asarray(snapshot["cage_sinker_node_ids"])
        mooring_ids = np.asarray(snapshot["cage_mooring_node_ids"])
        anchors = np.asarray(snapshot["cage_anchors"])

        if initial is not None:
            self._draw_projected_bag(ax, initial, ring_ids, "--", INITIAL_COLOR, 1.0)
        self._draw_projected_bag(ax, positions, ring_ids, "-", NET_COLOR, 1.6)

        top_closed = np.append(top_ids, top_ids[0])
        sinker_closed = np.append(sinker_ids, sinker_ids[0])
        ax.plot(
            positions[top_closed, 0],
            positions[top_closed, 2],
            color=COLLAR_COLOR,
            linewidth=2.2,
        )
        ax.plot(
            positions[sinker_closed, 0],
            positions[sinker_closed, 2],
            color=SINKER_COLOR,
            linewidth=2.0,
        )

        for node_id, anchor in zip(mooring_ids, anchors):
            ax.plot(
                [positions[node_id, 0], anchor[0]],
                [positions[node_id, 2], anchor[2]],
                color=MOORING_COLOR,
                linewidth=1.0,
                alpha=0.8,
            )
        ax.scatter(anchors[:, 0], anchors[:, 2], marker="X", s=30, color=MOORING_COLOR)

    def _draw_projected_bag(self, ax, positions, ring_ids, style, color, width):
        left = np.array([ring[np.argmin(positions[ring, 0])] for ring in ring_ids])
        right = np.array([ring[np.argmax(positions[ring, 0])] for ring in ring_ids])
        bottom_centre = positions.shape[0] - 1
        left = np.append(left, bottom_centre)
        right = np.append(right, bottom_centre)
        ax.plot(positions[left, 0], positions[left, 2], style, color=color, linewidth=width)
        ax.plot(positions[right, 0], positions[right, 2], style, color=color, linewidth=width)

    def _draw_xz_seabed(self, ax, model, h):
        if h is None:
            return
        h = np.asarray(h)
        anchors = np.asarray(model.topology.anchors)
        x_min = max(0.0, anchors[:, 0].min() - model.params.dx)
        x_max = min(model.params.nx * model.params.dx, anchors[:, 0].max() + model.params.dx)
        x = np.linspace(x_min, x_max, 100)
        y = np.mean(model.initial_positions[:, 1])
        x_index = np.clip((x / model.params.dx).astype(int), 0, model.params.nx - 1)
        y_index = int(np.clip(y / model.params.dy, 0, model.params.ny - 1))
        z = -h[y_index, x_index]
        ax.fill_between(x, z, z.min() - 1.0, color="0.55", alpha=0.45)
        ax.plot(x, z, color="0.35", linewidth=1.0)

    def _format_3d(self, ax, positions, anchors):
        points = np.vstack([positions, anchors])
        centre = np.mean(points, axis=0)
        span = np.maximum(np.ptp(points, axis=0), 1.0)
        radius = 0.55 * np.max(span)
        ax.set_xlim(centre[0] - radius, centre[0] + radius)
        ax.set_ylim(centre[1] - radius, centre[1] + radius)
        ax.set_zlim(min(points[:, 2].min() - 0.5, -1.0), max(0.5, points[:, 2].max() + 0.5))
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.set_box_aspect((1.0, 1.0, 0.75))
        ax.view_init(elev=23, azim=-58)

    def _add_component_legend(self, fig, include_initial):
        handles = [
            Line2D([0], [0], color=COLLAR_COLOR, linewidth=3.0, label="Floating collar"),
            Line2D([0], [0], color=SINKER_COLOR, linewidth=2.5, label="Sinker ring"),
            Line2D([0], [0], color=NET_COLOR, linewidth=1.5, label="Net bag"),
            Line2D([0], [0], color=MOORING_COLOR, linewidth=1.5, label="Moorings"),
        ]
        if include_initial:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=INITIAL_COLOR,
                    linewidth=1.0,
                    linestyle="--",
                    label="Initial shape",
                )
            )
        fig.legend(handles=handles, loc="upper right", frameon=False, ncol=len(handles))


def plot_cage_structure(model, state=None, h=None, save_path="fish_cage_structure.png", show=True):
    return FishCageDynamicsVisualizer().plot_structure(model, state, h, save_path, show)


def plot_cage_motion(snapshots, save_path="fish_cage_motion.png", show=True):
    return FishCageDynamicsVisualizer().plot_motion(snapshots, save_path, show)
