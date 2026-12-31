"""Calibrated LYS coordinate transforms with explicit shrinkScale isolation."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def axis_rotation(axis: int, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    if axis == 2:
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError(f"Invalid rotation axis: {axis}")


def lys_rotation(rotation_deg: dict[str, Any]) -> np.ndarray:
    """Validated column-vector Rz @ Ry @ Rx rotation from LYS Euler degrees."""
    angles = np.array([float(rotation_deg[k]) for k in ("x", "y", "z")], dtype=np.float64)
    if not np.isfinite(angles).all():
        raise ValueError("Non-finite native LYS rotation")
    rx, ry, rz = (axis_rotation(i, math.radians(a)) for i, a in enumerate(angles))
    return rz @ ry @ rx


def extract_resin_shrink_scale(scene: dict[str, Any]) -> tuple[float, float, float]:
    """Return export shrinkScale (x, y, z) multipliers separately from scene coordinates."""
    resins = scene.get("resins") or {}
    sel = resins.get("selectedId")
    resin = (resins.get("byId") or {}).get(sel) or {}
    def _val(key: str) -> float:
        entry = resin.get(key)
        if isinstance(entry, dict) and entry.get("value") is not None:
            v = float(entry["value"])
            return v / 100.0 if entry.get("unit") == "%" else v
        return 1.0
    return (_val("shrinkScaleX"), _val("shrinkScaleY"), _val("shrinkScaleZ"))


def object_to_scene(
    points: np.ndarray,
    rotation_deg: dict[str, Any],
    position: dict[str, Any],
    scale: dict[str, Any],
    mesh_vertices_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Transform unrotated object-local points into LYS scene coordinates (no shrinkScale).

    Returns ``(transformed_points, z_shift_applied)``. Supports general positive
    scale cleanly by scaling before RzRyRx rotation and then lifting so min Z = position.z
    when ``mesh_vertices_raw`` is provided.
    """
    pts = np.asarray(points, dtype=np.float64)
    s = np.array([float(scale.get(k, 1.0)) for k in ("x", "y", "z")], dtype=np.float64)
    p = np.array([float(position.get(k, 0.0)) for k in ("x", "y", "z")], dtype=np.float64)
    if not (np.isfinite(s).all() and np.isfinite(p).all() and np.all(s > 0)):
        raise ValueError("Invalid object scale or position")
    rot = lys_rotation(rotation_deg)
    moved = (pts * s) @ rot.T
    if mesh_vertices_raw is not None:
        v_moved = (np.asarray(mesh_vertices_raw, dtype=np.float64) * s) @ rot.T
        min_z = float(v_moved[:, 2].min())
        dz = p[2] - min_z
    else:
        dz = 0.0
    out = moved + np.array([p[0], p[1], dz])
    return out, dz


def scene_vectors(vectors: np.ndarray, rotation_deg: dict[str, Any]) -> np.ndarray:
    """Rotate normal/direction vectors into LYS scene frame (normalized)."""
    rot = lys_rotation(rotation_deg)
    out = np.asarray(vectors, dtype=np.float64) @ rot.T
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return out / norms
