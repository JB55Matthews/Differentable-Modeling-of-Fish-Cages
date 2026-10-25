"""One-way fluid-to-structure dynamics for a flexible fish cage.

This module is intentionally separate from the hydrodynamic kernels. The water
solver supplies velocity and free-surface fields; this module advances a
Lagrangian cage mesh. Cage forces are not yet returned to the water solver.

The reduced model follows the lumped-mass/net-panel approach used by Huang,
Tang, and Liu (2006) and the normal/tangential screen-force decomposition used
by Kristiansen and Faltinsen (2012). It represents a floating collar, flexible
net panels, a weighted sinker ring, a flat net bottom, and seabed moorings.
"""

from dataclasses import dataclass
from functools import partial

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from fish_farm import FishFarmLayout
from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


@dataclass(frozen=True)
class CageDynamicsConfig:
    """Physical and numerical settings for the reduced cage model."""

    n_around: int = 24
    n_cylindrical_rings: int = 4
    n_moorings: int = 4
    anchor_radius_factor: float = 2.0
    mooring_rest_fraction: float = 0.97
    fluid_density: float = 1025.0
    net_solidity: float = 0.20
    normal_drag_coefficient: float = 1.1
    tangential_drag_coefficient: float = 0.1
    node_mass: float = 20.0
    collar_node_mass: float = 40.0
    net_axial_rigidity: float = 2500.0
    collar_axial_rigidity: float = 20000.0
    sinker_ring_axial_rigidity: float = 20000.0
    mooring_axial_rigidity: float = 15000.0
    sinker_submerged_weight: float = 1500.0
    collar_tube_diameter: float = 0.25
    structural_damping: float = 20.0
    structural_substeps: int = 4
    equilibrium_steps: int = 10000
    equilibrium_velocity_tolerance: float = 1e-5
    equilibrium_acceleration_tolerance: float = 1e-5

    def __post_init__(self):
        if self.n_around < 8:
            raise ValueError("n_around must be at least 8.")
        if self.n_cylindrical_rings < 2:
            raise ValueError("n_cylindrical_rings must be at least 2.")
        if self.n_moorings < 2 or self.n_moorings > self.n_around:
            raise ValueError("n_moorings must be between 2 and n_around.")
        if self.sinker_submerged_weight < 0.0:
            raise ValueError("sinker_submerged_weight cannot be negative.")
        if self.structural_substeps < 1:
            raise ValueError("structural_substeps must be positive.")
        if self.equilibrium_steps < 0:
            raise ValueError("equilibrium_steps cannot be negative.")
        if self.equilibrium_velocity_tolerance <= 0.0:
            raise ValueError("equilibrium_velocity_tolerance must be positive.")
        if self.equilibrium_acceleration_tolerance <= 0.0:
            raise ValueError("equilibrium_acceleration_tolerance must be positive.")


@struct.dataclass
class CageDynamicsState:
    """Positions and velocities of the cage's lumped-mass nodes."""

    positions: chex.Array  # shape (n_nodes, 3), physical (x, y, z) coordinates
    velocities: chex.Array  # shape (n_nodes, 3), physical velocity in m/s


@dataclass(frozen=True)
class CageTopology:
    """Static mesh connectivity used by dynamics and visualization."""

    triangles: np.ndarray
    edges: np.ndarray
    ring_node_ids: np.ndarray
    top_node_ids: np.ndarray
    sinker_node_ids: np.ndarray
    mooring_node_ids: np.ndarray
    anchors: np.ndarray


class FishCageDynamics:
    """Advance one flexible cage without modifying the core water solver."""

    def __init__(
        self,
        params: SimParams3D,
        config: CageDynamicsConfig,
        topology: CageTopology,
        initial_positions: chex.Array,
        edge_rest_lengths: chex.Array,
        edge_axial_rigidity: chex.Array,
        edge_tension_only: chex.Array,
        node_masses: chex.Array,
        mooring_rest_lengths: chex.Array,
        reference_radius: float | None = None,
    ):
        self.params = params
        self.config = config
        self.topology = topology

        self.triangles = jnp.asarray(topology.triangles, dtype=jnp.int32)
        self.edges = jnp.asarray(topology.edges, dtype=jnp.int32)
        self.top_node_ids = jnp.asarray(topology.top_node_ids, dtype=jnp.int32)
        self.sinker_node_ids = jnp.asarray(topology.sinker_node_ids, dtype=jnp.int32)
        self.mooring_node_ids = jnp.asarray(topology.mooring_node_ids, dtype=jnp.int32)
        self.anchors = jnp.asarray(topology.anchors)
        self.initial_positions = jnp.asarray(initial_positions)
        self.edge_rest_lengths = jnp.asarray(edge_rest_lengths)
        self.edge_axial_rigidity = jnp.asarray(edge_axial_rigidity)
        self.edge_tension_only = jnp.asarray(edge_tension_only)
        self.node_masses = jnp.asarray(node_masses)
        self.mooring_rest_lengths = jnp.asarray(mooring_rest_lengths)
        if reference_radius is None:
            top = self.initial_positions[self.top_node_ids]
            centre = jnp.mean(top[:, :2], axis=0)
            reference_radius = jnp.mean(
                jnp.linalg.norm(top[:, :2] - centre, axis=1)
            )
        self.reference_radius = reference_radius

    def initial_state(self) -> CageDynamicsState:
        """Return the undeformed cage at rest."""
        return CageDynamicsState(
            positions=self.initial_positions,
            velocities=jnp.zeros_like(self.initial_positions),
        )

    def with_initial_state(self, state: CageDynamicsState):
        """Return the same physical model referenced to an equilibrated state."""
        return FishCageDynamics(
            params=self.params,
            config=self.config,
            topology=self.topology,
            initial_positions=state.positions,
            edge_rest_lengths=self.edge_rest_lengths,
            edge_axial_rigidity=self.edge_axial_rigidity,
            edge_tension_only=self.edge_tension_only,
            node_masses=self.node_masses,
            mooring_rest_lengths=self.mooring_rest_lengths,
            reference_radius=self.reference_radius,
        )

    @partial(jax.jit, static_argnums=0)
    def equilibrate(
        self,
        cage: CageDynamicsState,
        calm_water: SimState3D,
    ) -> tuple[CageDynamicsState, chex.Array, chex.Array, chex.Array]:
        """Relax until node speed and residual acceleration are both small."""
        def residuals(state):
            force = self._total_force(state, calm_water)
            acceleration = force / self.node_masses[:, None]
            max_speed = jnp.max(jnp.linalg.norm(state.velocities, axis=1))
            max_acceleration = jnp.max(jnp.linalg.norm(acceleration, axis=1))
            return max_speed, max_acceleration

        max_speed, max_acceleration = residuals(cage)

        def condition(carry):
            step, _, speed, acceleration = carry
            unsettled = jnp.logical_or(
                speed > self.config.equilibrium_velocity_tolerance,
                acceleration > self.config.equilibrium_acceleration_tolerance,
            )
            return jnp.logical_and(step < self.config.equilibrium_steps, unsettled)

        def body(carry):
            step, state, _, _ = carry
            state = self.step(state, calm_water)
            speed, acceleration = residuals(state)
            return step + 1, state, speed, acceleration

        step, cage, max_speed, max_acceleration = jax.lax.while_loop(
            condition,
            body,
            (jnp.array(0), cage, max_speed, max_acceleration),
        )
        cage = cage.replace(velocities=jnp.zeros_like(cage.velocities))
        return cage, step, max_speed, max_acceleration

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        cage: CageDynamicsState,
        water: SimState3D,
    ) -> CageDynamicsState:
        """Advance the cage once over one hydrodynamic time step.

        The nodal equation is

            m_i x_ddot_i = F_screen + F_net + F_mooring
                            + F_weight + F_surface + F_damping.

        A semi-implicit Euler update is substepped because net and mooring
        stiffnesses generally have a shorter time scale than the water flow.
        """
        dt = self.params.dt / self.config.structural_substeps

        def substep(state, _):
            force = self._total_force(state, water)
            acceleration = force / self.node_masses[:, None]
            velocity = state.velocities + dt * acceleration
            position = state.positions + dt * velocity
            return CageDynamicsState(position, velocity), None

        cage, _ = jax.lax.scan(
            substep,
            cage,
            None,
            length=self.config.structural_substeps,
        )
        return cage

    def _total_force(
        self,
        cage: CageDynamicsState,
        water: SimState3D,
    ) -> chex.Array:
        force = self._screen_force(cage, water)
        force = force + self._structural_force(cage.positions)
        force = force + self._mooring_force(cage.positions)
        force = force - self.config.structural_damping * cage.velocities

        sinker_force = jnp.array([0.0, 0.0, -self.config.sinker_submerged_weight])
        force = force.at[self.sinker_node_ids].add(
            sinker_force / self.sinker_node_ids.shape[0]
        )

        # Linear hydrostatic restoring of the floating collar about local eta.
        top_positions = cage.positions[self.top_node_ids]
        top_velocities = cage.velocities[self.top_node_ids]
        surface = self._sample_surface(water, top_positions[:, :2])
        waterplane_area = (
            2.0
            * jnp.pi
            * self._initial_radius()
            * self.config.collar_tube_diameter
        )
        heave_stiffness = (
            self.config.fluid_density
            * self.params.g
            * waterplane_area
            / self.top_node_ids.shape[0]
        )
        heave = -heave_stiffness * (top_positions[:, 2] - surface)
        heave = heave - self.config.structural_damping * top_velocities[:, 2]
        force = force.at[self.top_node_ids, 2].add(heave)
        return force

    def _screen_force(
        self,
        cage: CageDynamicsState,
        water: SimState3D,
    ) -> chex.Array:
        """Normal/tangential screen drag on each triangular net panel."""
        points = cage.positions[self.triangles]
        panel_velocity = jnp.mean(cage.velocities[self.triangles], axis=1)
        centroid = jnp.mean(points, axis=1)
        fluid_velocity = self._sample_velocity(water, centroid)
        relative_velocity = fluid_velocity - panel_velocity

        area_vector = 0.5 * jnp.cross(
            points[:, 1] - points[:, 0],
            points[:, 2] - points[:, 0],
        )
        area = jnp.linalg.norm(area_vector, axis=1)
        normal = area_vector / jnp.maximum(area[:, None], 1e-8)

        normal_speed = jnp.sum(relative_velocity * normal, axis=1)
        normal_velocity = normal_speed[:, None] * normal
        tangential_velocity = relative_velocity - normal_velocity
        tangential_speed = jnp.linalg.norm(tangential_velocity, axis=1)

        coefficient = 0.5 * self.config.fluid_density * self.config.net_solidity
        panel_force = coefficient * area[:, None] * (
            self.config.normal_drag_coefficient
            * jnp.abs(normal_speed)[:, None]
            * normal_velocity
            + self.config.tangential_drag_coefficient
            * tangential_speed[:, None]
            * tangential_velocity
        )

        force = jnp.zeros_like(cage.positions)
        share = panel_force / 3.0
        force = force.at[self.triangles[:, 0]].add(share)
        force = force.at[self.triangles[:, 1]].add(share)
        force = force.at[self.triangles[:, 2]].add(share)
        return force

    def _structural_force(self, positions: chex.Array) -> chex.Array:
        """Axial net/collar force; net elements carry tension only."""
        first = self.edges[:, 0]
        second = self.edges[:, 1]
        delta = positions[second] - positions[first]
        length = jnp.linalg.norm(delta, axis=1)
        strain = (length - self.edge_rest_lengths) / jnp.maximum(
            self.edge_rest_lengths, 1e-8
        )
        effective_strain = jnp.where(
            self.edge_tension_only,
            jnp.maximum(strain, 0.0),
            strain,
        )
        magnitude = self.edge_axial_rigidity * effective_strain
        edge_force = magnitude[:, None] * delta / jnp.maximum(length[:, None], 1e-8)

        force = jnp.zeros_like(positions)
        force = force.at[first].add(edge_force)
        force = force.at[second].add(-edge_force)
        return force

    def _mooring_force(self, positions: chex.Array) -> chex.Array:
        """Extension-only axial force from cage attachment nodes to anchors."""
        magnitude = self.mooring_tensions(positions)
        attachment = positions[self.mooring_node_ids]
        delta = self.anchors - attachment
        length = jnp.linalg.norm(delta, axis=1)
        mooring_force = magnitude[:, None] * delta / jnp.maximum(length[:, None], 1e-8)
        return jnp.zeros_like(positions).at[self.mooring_node_ids].add(mooring_force)

    def mooring_tensions(self, positions: chex.Array) -> chex.Array:
        """Return the extension-only tension magnitude of every mooring line."""
        attachment = positions[self.mooring_node_ids]
        length = jnp.linalg.norm(self.anchors - attachment, axis=1)
        strain = jnp.maximum(
            (length - self.mooring_rest_lengths)
            / jnp.maximum(self.mooring_rest_lengths, 1e-8),
            0.0,
        )
        return self.config.mooring_axial_rigidity * strain

    def _sample_surface(self, water: SimState3D, xy: chex.Array) -> chex.Array:
        x_index, y_index = self._horizontal_indices(xy)
        return water.eta[y_index, x_index]

    def _sample_velocity(
        self,
        water: SimState3D,
        positions: chex.Array,
    ) -> chex.Array:
        """Sample cell-centred horizontal flow at moving panel centroids."""
        x_index, y_index = self._horizontal_indices(positions[:, :2])
        surface = water.eta[y_index, x_index]
        depth = jnp.maximum(water.h[y_index, x_index] + surface, self.params.min_depth)
        relative_depth = jnp.clip((surface - positions[:, 2]) / depth, 0.0, 1.0)
        layer = jnp.clip(
            jnp.floor(relative_depth * self.params.nz).astype(jnp.int32),
            0,
            self.params.nz - 1,
        )

        u_cell = 0.5 * (water.u[:, :, :-1] + water.u[:, :, 1:])
        v_cell = 0.5 * (water.v[:, :-1, :] + water.v[:, 1:, :])
        u = u_cell[layer, y_index, x_index]
        v = v_cell[layer, y_index, x_index]

        # omega is a sigma-coordinate velocity, not physical vertical velocity.
        # The first cage model therefore uses horizontal water velocity only.
        return jnp.stack([u, v, jnp.zeros_like(u)], axis=1)

    def _horizontal_indices(self, xy: chex.Array):
        x_index = jnp.clip(
            jnp.floor(xy[:, 0] / self.params.dx).astype(jnp.int32),
            0,
            self.params.nx - 1,
        )
        y_index = jnp.clip(
            jnp.floor(xy[:, 1] / self.params.dy).astype(jnp.int32),
            0,
            self.params.ny - 1,
        )
        return x_index, y_index

    def _initial_radius(self):
        return self.reference_radius


def create_single_cage_dynamics(
    layout: FishFarmLayout,
    params: SimParams3D,
    h: chex.Array,
    config: CageDynamicsConfig | None = None,
) -> tuple[FishCageDynamics, CageDynamicsState]:
    """Build a flexible structural mesh for a one-cage layout."""
    if len(layout.cages) != 1:
        raise ValueError("Moving-cage dynamics currently supports one cage at a time.")

    config = config or CageDynamicsConfig()
    cage = layout.cages[0]
    h_np = np.asarray(h)
    local_depth = _sample_bathymetry(h_np, cage.center_x, cage.center_y, params)
    if cage.draft >= local_depth:
        raise ValueError(
            f"Cage draft ({cage.draft:.3f} m) must be less than local depth "
            f"({local_depth:.3f} m)."
        )

    positions, ring_node_ids = _build_net_nodes(cage, config)
    triangles = _build_triangles(config, ring_node_ids)
    edges, edge_kind = _build_edges(config, ring_node_ids)

    top_node_ids = ring_node_ids[0]
    sinker_node_ids = ring_node_ids[-1]
    mooring_node_ids = top_node_ids[
        np.linspace(0, config.n_around, config.n_moorings, endpoint=False, dtype=int)
    ]
    anchors = _build_anchors(cage, config, params, h_np)

    edge_delta = positions[edges[:, 1]] - positions[edges[:, 0]]
    edge_rest_lengths = np.linalg.norm(edge_delta, axis=1)
    edge_axial_rigidity = np.where(
        edge_kind == 1,
        config.collar_axial_rigidity,
        np.where(
            edge_kind == 2,
            config.sinker_ring_axial_rigidity,
            config.net_axial_rigidity,
        ),
    )
    edge_tension_only = edge_kind == 0

    masses = np.full(positions.shape[0], config.node_mass, dtype=np.float32)
    masses[top_node_ids] = config.collar_node_mass
    mooring_lengths = np.linalg.norm(anchors - positions[mooring_node_ids], axis=1)
    mooring_rest_lengths = config.mooring_rest_fraction * mooring_lengths

    topology = CageTopology(
        triangles=triangles,
        edges=edges,
        ring_node_ids=ring_node_ids,
        top_node_ids=top_node_ids,
        sinker_node_ids=sinker_node_ids,
        mooring_node_ids=mooring_node_ids,
        anchors=anchors,
    )
    model = FishCageDynamics(
        params=params,
        config=config,
        topology=topology,
        initial_positions=jnp.asarray(positions),
        edge_rest_lengths=jnp.asarray(edge_rest_lengths),
        edge_axial_rigidity=jnp.asarray(edge_axial_rigidity),
        edge_tension_only=jnp.asarray(edge_tension_only),
        node_masses=jnp.asarray(masses),
        mooring_rest_lengths=jnp.asarray(mooring_rest_lengths),
    )
    return model, model.initial_state()


def _build_net_nodes(cage, config):
    theta = np.linspace(0.0, 2.0 * np.pi, config.n_around, endpoint=False)
    ring_depths = np.linspace(
        cage.top_depth,
        cage.bottom_depth,
        config.n_cylindrical_rings,
    )

    rings = []
    ring_node_ids = []
    for ring_index, depth in enumerate(ring_depths):
        ring = np.column_stack(
            [
                cage.center_x + cage.radius * np.cos(theta),
                cage.center_y + cage.radius * np.sin(theta),
                np.full(config.n_around, -depth),
            ]
        )
        start = ring_index * config.n_around
        ring_node_ids.append(np.arange(start, start + config.n_around))
        rings.append(ring)

    bottom_centre = np.array([[cage.center_x, cage.center_y, -cage.bottom_depth]])
    positions = np.vstack([*rings, bottom_centre]).astype(np.float32)
    return positions, np.asarray(ring_node_ids, dtype=np.int32)


def _build_triangles(config, ring_node_ids):
    triangles = []
    for upper, lower in zip(ring_node_ids[:-1], ring_node_ids[1:]):
        for index in range(config.n_around):
            next_index = (index + 1) % config.n_around
            triangles.append([upper[index], lower[index], lower[next_index]])
            triangles.append([upper[index], lower[next_index], upper[next_index]])

    bottom_centre = config.n_cylindrical_rings * config.n_around
    lower = ring_node_ids[-1]
    for index in range(config.n_around):
        next_index = (index + 1) % config.n_around
        triangles.append([lower[index], bottom_centre, lower[next_index]])
    return np.asarray(triangles, dtype=np.int32)


def _build_edges(config, ring_node_ids):
    edges = []
    kinds = []
    for ring_index, ring in enumerate(ring_node_ids):
        if ring_index == 0:
            ring_kind = 1
        elif ring_index == len(ring_node_ids) - 1:
            ring_kind = 2
        else:
            ring_kind = 0

        for index in range(config.n_around):
            edges.append([ring[index], ring[(index + 1) % config.n_around]])
            kinds.append(ring_kind)

        # Second-neighbour chords approximate the curvature stiffness of the
        # collar and tube-sinker without adding those constraints to the net.
        if ring_kind != 0:
            for index in range(config.n_around):
                edges.append([ring[index], ring[(index + 2) % config.n_around]])
                kinds.append(ring_kind)

    for upper, lower in zip(ring_node_ids[:-1], ring_node_ids[1:]):
        for index in range(config.n_around):
            next_index = (index + 1) % config.n_around
            edges.append([upper[index], lower[index]])
            edges.append([upper[index], lower[next_index]])
            kinds.extend([0, 0])

    bottom_centre = config.n_cylindrical_rings * config.n_around
    for node_id in ring_node_ids[-1]:
        edges.append([node_id, bottom_centre])
        kinds.append(0)
    return np.asarray(edges, dtype=np.int32), np.asarray(kinds, dtype=np.int32)


def _build_anchors(cage, config, params, h):
    theta = np.linspace(0.0, 2.0 * np.pi, config.n_moorings, endpoint=False)
    radius = config.anchor_radius_factor * cage.radius
    x = cage.center_x + radius * np.cos(theta)
    y = cage.center_y + radius * np.sin(theta)
    z = np.array(
        [-_sample_bathymetry(h, x_i, y_i, params) for x_i, y_i in zip(x, y)]
    )
    return np.column_stack([x, y, z]).astype(np.float32)


def _sample_bathymetry(h, x, y, params):
    x_index = int(np.clip(np.floor(x / params.dx), 0, params.nx - 1))
    y_index = int(np.clip(np.floor(y / params.dy), 0, params.ny - 1))
    return float(h[y_index, x_index])
