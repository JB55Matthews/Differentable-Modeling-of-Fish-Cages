"""Portable run archives for simulations and optimization studies.

Archives are single compressed ``.npz`` files containing numerical arrays and
a JSON manifest. They never use pickle, so archived data can be loaded later
without importing JAX, Flax, the solver, or the cage model.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ARCHIVE_FORMAT = "swe-topological-opt-run"
ARCHIVE_VERSION = 1


class _ArchiveEncoder:
    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}

    def encode(self, value: Any):
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            if math.isfinite(value):
                return value
            return {"__kind__": "nonfinite_float", "value": str(value)}
        if isinstance(value, Path):
            return {"__kind__": "path", "value": str(value)}
        if isinstance(value, np.generic):
            return self.encode(value.item())
        if is_dataclass(value) and not isinstance(value, type):
            return {
                "__kind__": "dataclass",
                "class": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {
                    field.name: self.encode(getattr(value, field.name))
                    for field in fields(value)
                },
            }
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError("Archive dictionaries must use string keys.")
            return {
                "__kind__": "dict",
                "items": {key: self.encode(item) for key, item in value.items()},
            }
        if isinstance(value, (list, tuple)):
            return {
                "__kind__": "tuple" if isinstance(value, tuple) else "list",
                "items": [self.encode(item) for item in value],
            }
        if isinstance(value, np.ndarray) or hasattr(value, "__array__"):
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError("Object arrays cannot be stored in a portable archive.")
            key = f"array_{len(self.arrays):06d}"
            self.arrays[key] = array
            return {
                "__kind__": "array",
                "key": key,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
        raise TypeError(f"Unsupported archive value: {type(value).__name__}")


def _decode(node, arrays):
    if not isinstance(node, dict) or "__kind__" not in node:
        return node

    kind = node["__kind__"]
    if kind == "array":
        return np.array(arrays[node["key"]])
    if kind == "dict":
        return {key: _decode(value, arrays) for key, value in node["items"].items()}
    if kind in {"list", "tuple"}:
        items = [_decode(value, arrays) for value in node["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "dataclass":
        result = {
            key: _decode(value, arrays)
            for key, value in node["fields"].items()
        }
        result["__class__"] = node["class"]
        return result
    if kind == "path":
        return node["value"]
    if kind == "nonfinite_float":
        return float(node["value"])
    raise ValueError(f"Unknown archive node kind: {kind}")


def save_run_archive(
    path: str | Path,
    *,
    kind: str,
    data: dict[str, Any],
    compressed: bool = True,
) -> Path:
    """Save arbitrary nested run data in one portable NPZ archive."""
    destination = Path(path)
    if destination.suffix != ".npz":
        destination = destination.with_suffix(".npz")
    destination.parent.mkdir(parents=True, exist_ok=True)

    encoder = _ArchiveEncoder()
    encoded_data = encoder.encode(data)
    manifest = {
        "format": ARCHIVE_FORMAT,
        "version": ARCHIVE_VERSION,
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data": encoded_data,
    }
    payload = {
        **encoder.arrays,
        "__manifest__": np.asarray(json.dumps(manifest, separators=(",", ":"))),
    }
    writer = np.savez_compressed if compressed else np.savez
    writer(destination, **payload)
    return destination


def load_run_archive(path: str | Path) -> dict[str, Any]:
    """Load an archive into NumPy arrays and ordinary Python containers."""
    with np.load(path, allow_pickle=False) as stored:
        manifest = json.loads(str(stored["__manifest__"].item()))
        if manifest.get("format") != ARCHIVE_FORMAT:
            raise ValueError("This is not a supported SWE run archive.")
        if manifest.get("version") != ARCHIVE_VERSION:
            raise ValueError(
                f"Unsupported archive version: {manifest.get('version')}"
            )
        data = _decode(manifest["data"], stored)
    return {
        "kind": manifest["kind"],
        "created_utc": manifest["created_utc"],
        "data": data,
    }


_SNAPSHOT_STATIC_KEYS = {
    "farm_interior_2d",
    "farm_net_3d",
    "farm_cage_id_3d",
    "cage_initial_positions",
    "cage_triangles",
    "cage_edges",
    "cage_ring_node_ids",
    "cage_top_node_ids",
    "cage_sinker_node_ids",
    "cage_mooring_node_ids",
    "cage_anchors",
}
_SNAPSHOT_DIAGNOSTIC_KEYS = {
    "cage_diagnostic_times",
    "cage_mooring_tensions",
    "cage_volume",
    "cage_state_times",
    "cage_position_history",
    "cage_velocity_history",
}


def _combine_cage_diagnostics(snapshots):
    diagnostic_snapshots = [
        snapshot for snapshot in snapshots
        if "cage_diagnostic_times" in snapshot
    ]
    if not diagnostic_snapshots:
        return {}
    return {
        "time": np.concatenate([
            np.asarray(snapshot["cage_diagnostic_times"])
            for snapshot in diagnostic_snapshots
        ]),
        "mooring_tensions": np.concatenate([
            np.asarray(snapshot["cage_mooring_tensions"])
            for snapshot in diagnostic_snapshots
        ]),
        "cage_volume": np.concatenate([
            np.asarray(snapshot["cage_volume"])
            for snapshot in diagnostic_snapshots
        ]),
    }


def _combine_cage_state_history(snapshots):
    state_snapshots = [
        snapshot for snapshot in snapshots
        if "cage_position_history" in snapshot
    ]
    if not state_snapshots:
        return {}
    return {
        "time": np.concatenate([
            np.asarray(snapshot["cage_state_times"])
            for snapshot in state_snapshots
        ]),
        "positions": np.concatenate([
            np.asarray(snapshot["cage_position_history"])
            for snapshot in state_snapshots
        ]),
        "velocities": np.concatenate([
            np.asarray(snapshot["cage_velocity_history"])
            for snapshot in state_snapshots
        ]),
    }


def save_forward_simulation_archive(
    path: str | Path,
    *,
    snapshots,
    params,
    initial_state,
    run_config: dict[str, Any],
    farm_layout=None,
    cage_dynamics_config=None,
) -> Path:
    """Save all retained forward-run fields without repeating static arrays."""
    static_data = {}
    dynamic_snapshots = []
    for snapshot in snapshots:
        for key in _SNAPSHOT_STATIC_KEYS:
            if key in snapshot and key not in static_data:
                static_data[key] = snapshot[key]
        dynamic_snapshots.append({
            key: value
            for key, value in snapshot.items()
            if key not in _SNAPSHOT_STATIC_KEYS
            and key not in _SNAPSHOT_DIAGNOSTIC_KEYS
        })

    layout_data = None
    if farm_layout is not None:
        layout_data = {"cages": farm_layout.cages}

    return save_run_archive(
        path,
        kind="forward_simulation_3d",
        data={
            "run_config": run_config,
            "units": {
                "time": "s",
                "eta": "m",
                "u_all": "m/s",
                "v_all": "m/s",
                "omega": "sigma-coordinate velocity",
                "bathymetry": "m positive downward",
                "cage_positions": "m",
                "cage_velocities": "m/s",
                "mooring_tensions": "N",
                "cage_volume": "m^3",
            },
            "params": params,
            "initial_state": initial_state,
            "snapshots": dynamic_snapshots,
            "static_geometry_and_masks": static_data,
            "cage_diagnostics": _combine_cage_diagnostics(snapshots),
            "cage_state_history": _combine_cage_state_history(snapshots),
            "farm_layout": layout_data,
            "cage_dynamics_config": cage_dynamics_config,
        },
    )


def save_topology_optimization_archive(
    path: str | Path,
    *,
    history,
    base_state,
    params,
    run_config: dict[str, Any],
) -> Path:
    return save_run_archive(
        path,
        kind="topology_optimization_3d",
        data={
            "run_config": run_config,
            "units": {
                "loss": "objective-dependent",
                "impact": "integrated eta^2 objective",
                "volume": "m^3",
                "h_added": "m",
            },
            "params": params,
            "base_state": base_state,
            "history": history,
        },
    )


def save_mooring_optimization_archive(
    path: str | Path,
    *,
    result,
    params,
    optimization_config,
    dynamics_config,
    bathymetry_config,
    run_config: dict[str, Any],
    forward_comparison=None,
) -> Path:
    return save_run_archive(
        path,
        kind="mooring_placement_optimization",
        data={
            "run_config": run_config,
            "units": {
                "simulation_time": "s",
                "batch_loss_kn": "kN",
                "loss_kn": "kN",
                "exact_peak_kn": "kN",
                "rms_kn": "kN",
                "line_peak_kn": "kN",
                "tension_history_kn": "kN",
                "center_x": "m",
                "center_y": "m",
                "rotation_degrees": "degrees",
                "anchors": "m",
                "attachment_xy": "m",
                "bathymetry": "m positive downward",
                "cage_positions": "m",
                "cage_velocities": "m/s",
                "mooring_tensions": "N",
                "cage_volume": "m^3",
                "eta": "m",
                "u_all": "m/s",
                "v_all": "m/s",
                "omega": "sigma-coordinate velocity",
            },
            "params": params,
            "optimization_config": optimization_config,
            "dynamics_config": dynamics_config,
            "bathymetry_config": bathymetry_config,
            "result": result,
            "forward_comparison": forward_comparison,
        },
    )
