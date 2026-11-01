"""Per-timestep engineering diagnostics for the moving fish cage."""

from functools import partial

import chex
import jax
import jax.numpy as jnp
from flax import struct

from fish_farm_dynamics import CageDynamicsState, FishCageDynamics


@struct.dataclass
class CageStepDiagnostics:
    """Small diagnostic output emitted after each coupled simulation step."""

    mooring_tensions: chex.Array  # shape (n_moorings,), N
    cage_volume: chex.Array  # scalar, m^3


class FishCageDiagnostics:
    """Measure mooring tensions and enclosed cage volume without changing motion."""

    def __init__(self, model: FishCageDynamics):
        self.model = model
        self.triangles = jnp.asarray(model.topology.triangles, dtype=jnp.int32)
        self.top_node_ids = jnp.asarray(model.topology.top_node_ids, dtype=jnp.int32)

    @partial(jax.jit, static_argnums=0)
    def evaluate(self, cage: CageDynamicsState) -> CageStepDiagnostics:
        """Evaluate both requested diagnostics for one cage state."""
        return CageStepDiagnostics(
            mooring_tensions=self.model.mooring_tensions(cage.positions),
            cage_volume=self.enclosed_volume(cage.positions),
        )

    @partial(jax.jit, static_argnums=0)
    def enclosed_volume(self, positions: chex.Array) -> chex.Array:
        """Volume of the net bag closed by a fan across its open top collar."""
        origin = jnp.mean(positions, axis=0)

        panels = positions[self.triangles] - origin
        panel_volume = jnp.sum(
            jnp.einsum(
                "ij,ij->i",
                panels[:, 0],
                jnp.cross(panels[:, 1], panels[:, 2]),
            )
        )

        top = positions[self.top_node_ids]
        top_centre = jnp.mean(top, axis=0)
        top_current = top
        top_next = jnp.roll(top, shift=-1, axis=0)
        cap_volume = jnp.sum(
            jnp.einsum(
                "ij,ij->i",
                jnp.broadcast_to(top_centre - origin, top_current.shape),
                jnp.cross(top_current - origin, top_next - origin),
            )
        )

        return jnp.abs(panel_volume + cap_volume) / 6.0
