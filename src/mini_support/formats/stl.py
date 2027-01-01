"""Lightweight NumPy binary & ASCII STL triangle reader."""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

_BINARY_TRI_DTYPE = np.dtype([
    ("normal", "<f4", (3,)),
    ("v0", "<f4", (3,)),
    ("v1", "<f4", (3,)),
    ("v2", "<f4", (3,)),
    ("attr", "<u2"),
])


def read_stl_triangles(path: str | Path) -> np.ndarray:
    """Read binary or ASCII STL into an ``(F, 3, 3) float64`` triangle array."""
    return parse_stl_triangles(Path(path).read_bytes(), path)


def parse_stl_triangles(raw: bytes, path="<bytes>") -> np.ndarray:
    """Parse the same byte snapshot used for face-mask validation."""
    if len(raw) < 84:
        raise ValueError(f"STL file too small: {path}")

    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_bin = 84 + tri_count * 50
    if expected_bin == len(raw) and tri_count > 0:
        arr = np.frombuffer(raw, dtype=_BINARY_TRI_DTYPE, count=tri_count, offset=84)
        tris = np.empty((tri_count, 3, 3), dtype=np.float64)
        tris[:, 0, :] = arr["v0"]
        tris[:, 1, :] = arr["v1"]
        tris[:, 2, :] = arr["v2"]
        return tris

    # Fallback: ASCII STL
    text = raw.decode("utf-8", errors="ignore")
    verts: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError(f"Unable to parse STL (neither valid binary nor ASCII): {path}")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def write_stl_triangles(
    out_path: str | Path,
    triangles: np.ndarray,
    *,
    header_text: str = "mini-support v0.7.5 supported binary STL",
) -> dict[str, int | str]:
    """Write ``(F, 3, 3)`` triangles to a binary STL file (strict copy-on-write)."""
    target = Path(out_path).resolve()
    if target.exists():
        raise FileExistsError(f"Copy-on-write requires a new output path: {target}")
    tris = np.asarray(triangles, dtype="<f4")
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValueError("Expected non-empty (F, 3, 3) triangles")

    e1 = tris[:, 1, :].astype(np.float64) - tris[:, 0, :].astype(np.float64)
    e2 = tris[:, 2, :].astype(np.float64) - tris[:, 0, :].astype(np.float64)
    nrm = np.cross(e1, e2)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(lens > 1e-12, nrm / np.where(lens > 1e-12, lens, 1.0), 0.0).astype("<f4")

    arr = np.zeros(len(tris), dtype=_BINARY_TRI_DTYPE)
    arr["normal"] = nrm
    arr["v0"] = tris[:, 0, :]
    arr["v1"] = tris[:, 1, :]
    arr["v2"] = tris[:, 2, :]

    hdr = header_text.encode("ascii", errors="ignore")[:80]
    hdr = hdr + b"\x00" * (80 - len(hdr))

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(arr.tobytes())

    return {
        "stl_output": str(target),
        "triangles": int(len(tris)),
        "bytes": 84 + len(tris) * 50,
    }
