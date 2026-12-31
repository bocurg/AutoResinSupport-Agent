"""Strict indexed LYS geometry layout."""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np


@dataclass(frozen=True)
class IndexedMeshLayout:
    version: int
    index_count: int
    coordinate_count: int
    index_offset: int
    coordinate_offset: int


def indexed_mesh_layout(blob: bytes) -> IndexedMeshLayout:
    if len(blob) < 20:
        raise ValueError("Truncated geometry header")
    version, header, indices, coordinates, reserved = struct.unpack_from("<5I", blob)
    if version != 2 or header != 12 or reserved != 0:
        raise ValueError(
            f"Unsupported LYS geometry layout: version={version} header={header} reserved={reserved}"
        )
    if not indices or not coordinates or indices % 3 or coordinates % 3:
        raise ValueError("Invalid geometry counts")
    if len(blob) != 20 + 4 * (indices + coordinates):
        raise ValueError("Geometry payload length mismatch")
    return IndexedMeshLayout(version, indices, coordinates, 20, 20 + 4 * indices)


def decode_mesh_arrays(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices [V, 3] float32, faces [F, 3] uint32) in raw object space."""
    layout = indexed_mesh_layout(blob)
    faces = np.frombuffer(
        blob, dtype="<u4", count=layout.index_count, offset=layout.index_offset
    ).reshape(-1, 3).copy()
    vertices = np.frombuffer(
        blob, dtype="<f4", count=layout.coordinate_count, offset=layout.coordinate_offset
    ).reshape(-1, 3).copy()
    if faces.max() >= len(vertices):
        raise ValueError("Face index out of vertex bounds")
    return vertices, faces
