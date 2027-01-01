"""Raw STL face annotations. Schema v1 uses sorted [zero-based start, length] runs."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from ..formats.stl import parse_stl_triangles


def encode_rle(mask):
    bits = np.asarray(mask)
    if bits.ndim != 1 or bits.dtype != np.bool_:
        raise ValueError("expected a one-dimensional bool mask")
    ends = np.flatnonzero(np.diff(np.r_[False, bits, False]))
    return [[int(a), int(b-a)] for a, b in ends.reshape(-1, 2)]


def decode_rle(runs, face_count):
    if type(face_count) is not int or face_count < 0 or not isinstance(runs, list):
        raise ValueError("invalid face_count or RLE")
    result = np.zeros(face_count, bool)
    end = 0
    for run in runs:
        if (not isinstance(run, list) or len(run) != 2 or
                any(type(v) is not int for v in run)):
            raise ValueError("expected [start, length] integer runs")
        start, size = run
        if start < end or size <= 0 or start + size > face_count:
            raise ValueError("overlapping, unsorted or out-of-range RLE")
        end = start + size
        result[start:end] = True
    return result


@dataclass(frozen=True)
class FaceMask:
    stl_sha256: str
    user_sacrificial: np.ndarray
    user_protected: np.ndarray
    sacrificial_strength: str = "medium"

    def __post_init__(self):
        if not isinstance(self.stl_sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.stl_sha256):
            raise ValueError("invalid stl_sha256")
        if self.sacrificial_strength not in ("medium", "strong"):
            raise ValueError("invalid sacrificial_strength")
        for name in ("user_sacrificial", "user_protected"):
            bits = np.array(getattr(self, name), copy=True)
            if bits.dtype != np.bool_ or bits.ndim != 1 or not bits.size:
                raise ValueError("expected nonempty 1D bool mask")
            bits.flags.writeable = False
            object.__setattr__(self, name, bits)
        if self.user_protected.shape != self.user_sacrificial.shape:
            raise ValueError("mask sizes do not match")
        if np.any(self.user_protected & self.user_sacrificial):
            raise ValueError("sacrificial and protected faces overlap")

    @property
    def face_count(self):
        return len(self.user_protected)

    def to_dict(self):
        return dict(schema_version=1, stl_sha256=self.stl_sha256, face_count=self.face_count,
                    sacrificial_rle=encode_rle(self.user_sacrificial),
                    protected_rle=encode_rle(self.user_protected),
                    sacrificial_strength=self.sacrificial_strength)


def validate_face_mask(data, stl, face_count=None):
    """Accept STL bytes or a path. Pass the parsed count to avoid a second STL parse."""
    if isinstance(data, FaceMask):
        data = data.to_dict()
    fields = {"schema_version", "stl_sha256", "face_count", "sacrificial_rle",
              "protected_rle", "sacrificial_strength"}
    if (not isinstance(data, dict) or set(data) != fields or
            type(data["schema_version"]) is not int or data["schema_version"] != 1):
        raise ValueError("unsupported face mask schema")
    raw = stl if isinstance(stl, bytes) else Path(stl).read_bytes()
    if data["stl_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("STL SHA256 mismatch")
    if face_count is None:
        face_count = len(parse_stl_triangles(raw))
    if type(data["face_count"]) is not int or data["face_count"] != face_count:
        raise ValueError("STL face_count mismatch")
    return FaceMask(data["stl_sha256"], decode_rle(data["sacrificial_rle"], face_count),
                    decode_rle(data["protected_rle"], face_count), data["sacrificial_strength"])


def sidecar_mask_path(stl_path) -> Path:
    """Return the canonical sidecar face-mask path next to an STL file."""
    p = Path(stl_path)
    return p.with_name(f"{p.stem}.face_mask.json")


def find_sidecar_mask(stl_path, face_count=None) -> tuple[Path, FaceMask] | None:
    """Load and validate `<stem>.face_mask.json` beside `stl_path` if it exists."""
    sidecar = sidecar_mask_path(stl_path)
    if not sidecar.is_file():
        return None
    return sidecar, load_face_mask(sidecar, stl_path, face_count=face_count)


def load_face_mask(path, stl, face_count=None):
    return validate_face_mask(json.loads(Path(path).read_text(encoding="utf-8-sig")), stl, face_count)


def save_face_mask(path, mask: FaceMask):
    target = Path(path)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(json.dumps(mask.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
