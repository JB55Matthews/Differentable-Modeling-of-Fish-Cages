"""Fish-farm geometry and grid masks.

The main API intentionally contains no hydrodynamic source terms. It defines
where cages are on the solver grid so future forcing and diagnostics can use
the same regions without modifying the core 3D solver. Moving structural
physics is implemented separately in ``fish_farm_dynamics.py``.
"""

from dataclasses import dataclass

import chex
import jax.numpy as jnp
from flax import struct

from sim_params_3d import SimParams3D


@dataclass(frozen=True)
class CageGeometry:
    """Fixed cylindrical cage description in physical metres."""

    cage_id: int
    center_x: float
    center_y: float
    radius: float
    draft: float
    net_thickness: float = 1.0
    top_depth: float = 0.0
    include_bottom: bool = True

    def __post_init__(self):
        if self.cage_id <= 0:
            raise ValueError("cage_id must be positive so 0 can mean no cage.")
        if self.radius <= 0.0:
            raise ValueError("radius must be positive.")
        if self.draft <= 0.0:
            raise ValueError("draft must be positive.")
        if self.net_thickness <= 0.0:
            raise ValueError("net_thickness must be positive.")
        if self.top_depth < 0.0:
            raise ValueError("top_depth must be measured positive downward.")

    @property
    def bottom_depth(self) -> float:
        return self.top_depth + self.draft


@struct.dataclass
class FishFarmMasks:
    """Cage regions represented on the 3D solver grid."""

    interior_2d: chex.Array       # shape (ny, nx)
    net_2d: chex.Array            # shape (ny, nx)
    cage_id_2d: chex.Array        # shape (ny, nx), 0 means no cage
    interior_3d: chex.Array       # shape (nz, ny, nx)
    side_net_3d: chex.Array       # shape (nz, ny, nx)
    bottom_net_3d: chex.Array     # shape (nz, ny, nx)
    net_3d: chex.Array            # shape (nz, ny, nx)
    cage_id_3d: chex.Array        # shape (nz, ny, nx), 0 means no cage
    u_net_mask: chex.Array        # shape (nz, ny, nx + 1)
    v_net_mask: chex.Array        # shape (nz, ny + 1, nx)


class FishFarmLayout:
    """Collection of fixed cages that can be rasterized onto a solver grid."""

    def __init__(self, cages):
        self.cages = tuple(cages)
        if not self.cages:
            raise ValueError("FishFarmLayout requires at least one cage.")

        cage_ids = [cage.cage_id for cage in self.cages]
        if len(cage_ids) != len(set(cage_ids)):
            raise ValueError("Each cage_id must be unique.")

    @classmethod
    def single_cage(
        cls,
        center_x: float,
        center_y: float,
        radius: float,
        draft: float,
        net_thickness: float = 1.0,
        cage_id: int = 1,
        include_bottom: bool = True,
    ):
        """Create a layout containing one cylindrical cage."""
        return cls((
            CageGeometry(
                cage_id=cage_id,
                center_x=center_x,
                center_y=center_y,
                radius=radius,
                draft=draft,
                net_thickness=net_thickness,
                include_bottom=include_bottom,
            ),
        ))

    @classmethod
    def rectangular_farm(
        cls,
        origin_x: float,
        origin_y: float,
        rows: int,
        cols: int,
        spacing_x: float,
        spacing_y: float,
        radius: float,
        draft: float,
        net_thickness: float = 1.0,
        include_bottom: bool = True,
    ):
        """Create a regular farm layout for later multi-cage studies."""
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive.")

        cages = []
        cage_id = 1
        for row in range(rows):
            for col in range(cols):
                cages.append(
                    CageGeometry(
                        cage_id=cage_id,
                        center_x=origin_x + col * spacing_x,
                        center_y=origin_y + row * spacing_y,
                        radius=radius,
                        draft=draft,
                        net_thickness=net_thickness,
                        include_bottom=include_bottom,
                    )
                )
                cage_id += 1
        return cls(cages)

    def build_masks(self, params: SimParams3D, h: chex.Array | None = None) -> FishFarmMasks:
        """Rasterize cage geometry to cell-centred and velocity-face masks.

        Depth is measured positive downward from the free surface. If bathymetry
        is supplied, sigma-layer depths use the local depth; otherwise the
        deepest cage bottom is used as a uniform fallback depth.
        """
        x = (jnp.arange(params.nx) + 0.5) * params.dx
        y = (jnp.arange(params.ny) + 0.5) * params.dy
        x_grid, y_grid = jnp.meshgrid(x, y)

        if h is None:
            fallback_depth = max(cage.bottom_depth for cage in self.cages)
            h = jnp.full((params.ny, params.nx), fallback_depth)

        sigma_centres = (jnp.arange(params.nz) + 0.5) / params.nz
        depth_3d = sigma_centres[:, None, None] * h[None, :, :]

        interior_2d = jnp.zeros((params.ny, params.nx), dtype=jnp.float32)
        net_2d = jnp.zeros_like(interior_2d)
        cage_id_2d = jnp.zeros((params.ny, params.nx), dtype=jnp.int32)
        interior_3d = jnp.zeros((params.nz, params.ny, params.nx), dtype=jnp.float32)
        side_net_3d = jnp.zeros_like(interior_3d)
        bottom_net_3d = jnp.zeros_like(interior_3d)
        cage_id_3d = jnp.zeros((params.nz, params.ny, params.nx), dtype=jnp.int32)

        layer_thickness = h[None, :, :] / params.nz

        for cage in self.cages:
            radial_distance = jnp.sqrt(
                (x_grid - cage.center_x) ** 2 + (y_grid - cage.center_y) ** 2
            )
            inside_radius = radial_distance <= cage.radius
            side_annulus = jnp.abs(radial_distance - cage.radius) <= 0.5 * cage.net_thickness
            in_draft = (depth_3d >= cage.top_depth) & (depth_3d <= cage.bottom_depth)
            bottom_layer = (
                jnp.abs(depth_3d - cage.bottom_depth)
                <= jnp.maximum(0.5 * layer_thickness, 0.5 * cage.net_thickness)
            )

            cage_interior_2d = inside_radius.astype(jnp.float32)
            cage_net_2d = (side_annulus | (inside_radius & cage.include_bottom)).astype(jnp.float32)
            cage_interior_3d = (inside_radius[None, :, :] & in_draft).astype(jnp.float32)
            cage_side_net_3d = (side_annulus[None, :, :] & in_draft).astype(jnp.float32)
            cage_bottom_net_3d = (
                inside_radius[None, :, :] & bottom_layer & cage.include_bottom
            ).astype(jnp.float32)
            cage_net_3d = jnp.maximum(cage_side_net_3d, cage_bottom_net_3d)

            interior_2d = jnp.maximum(interior_2d, cage_interior_2d)
            net_2d = jnp.maximum(net_2d, cage_net_2d)
            interior_3d = jnp.maximum(interior_3d, cage_interior_3d)
            side_net_3d = jnp.maximum(side_net_3d, cage_side_net_3d)
            bottom_net_3d = jnp.maximum(bottom_net_3d, cage_bottom_net_3d)

            cage_id_2d = jnp.where(cage_interior_2d > 0.0, cage.cage_id, cage_id_2d)
            cage_id_3d = jnp.where(cage_interior_3d > 0.0, cage.cage_id, cage_id_3d)

        net_3d = jnp.maximum(side_net_3d, bottom_net_3d)
        u_net_mask = _cell_mask_to_u_faces(net_3d)
        v_net_mask = _cell_mask_to_v_faces(net_3d)

        return FishFarmMasks(
            interior_2d=interior_2d,
            net_2d=net_2d,
            cage_id_2d=cage_id_2d,
            interior_3d=interior_3d,
            side_net_3d=side_net_3d,
            bottom_net_3d=bottom_net_3d,
            net_3d=net_3d,
            cage_id_3d=cage_id_3d,
            u_net_mask=u_net_mask,
            v_net_mask=v_net_mask,
        )


def _cell_mask_to_u_faces(mask: chex.Array) -> chex.Array:
    """Map a cell-centred mask to x-face locations used by u."""
    left = jnp.pad(mask, ((0, 0), (0, 0), (1, 0)))
    right = jnp.pad(mask, ((0, 0), (0, 0), (0, 1)))
    return jnp.maximum(left, right)


def _cell_mask_to_v_faces(mask: chex.Array) -> chex.Array:
    """Map a cell-centred mask to y-face locations used by v."""
    lower = jnp.pad(mask, ((0, 0), (1, 0), (0, 0)))
    upper = jnp.pad(mask, ((0, 0), (0, 1), (0, 0)))
    return jnp.maximum(lower, upper)


def create_default_single_cage_layout(params: SimParams3D) -> FishFarmLayout:
    """Reference 12 m diameter, 6 m deep full-scale cage layout."""
    domain_x = params.nx * params.dx
    domain_y = params.ny * params.dy
    return FishFarmLayout.single_cage(
        center_x=(2.0 / 3.0) * domain_x,
        center_y=0.5 * domain_y,
        radius=6.0,
        draft=6.0,
        net_thickness=max(params.dx, params.dy),
    )
