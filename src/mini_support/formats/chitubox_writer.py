"""Strict copy-on-write CHITUBOX support writer (Task 1 locked implementation).

Verified empirically in CHITUBOX Pro (A/B fat-pillar test):
- ``test_A`` (parameter-only, stale cache): NO change in Pro preview/slicing.
- ``test_B`` (parameter + rebuilt 16-gon watertight 60-tri frustum cache): WORKS cleanly.

Therefore ``sync_cache=True`` is MANDATORY for all production writes.

Capabilities:
- Never overwrites source or pre-existing files (strict copy-on-write).
- Extracts posed model triangles directly in CHITUBOX support coordinates.
- Locks unknown topology (refuses resizing ``sub=6`` or unknown layouts).
- Supports ``resize_record()``, ``insert_standalone_support()``, and
  ``replace_all_supports()`` using validated 6-record ``[1, 9, 3, 4, 6, 6]`` chains
  with exact watertight frustums, properly centered/scaled ``sub=9`` knot spheres,
  and build-plate-locked (XY-only) ``sub=6`` raft pads.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

from .chitubox import ChituboxLayout, RECORD_SIZE, SupportRecord, TAG, iter_records, locate

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

STANDALONE_CHAIN = (1, 9, 3, 4, 6, 6)
FRUSTUM_SIDES = 16  # 32 side + 14 top cap + 14 bottom cap = 60 watertight tris = 2160 B
EXPECTED_FRUSTUM_BYTES = (FRUSTUM_SIDES * 2 + 2 * (FRUSTUM_SIDES - 2)) * 36


def _u32(buf: bytes | bytearray, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _f32(buf: bytes | bytearray, off: int) -> float:
    return struct.unpack_from("<f", buf, off)[0]


def _set_u32(buf: bytearray, off: int, value: int) -> None:
    struct.pack_into("<I", buf, off, int(value))


def _set_f32(buf: bytearray, off: int, value: float) -> None:
    struct.pack_into("<f", buf, off, float(value))


def _build_orthonormal_basis(axis: tuple[float, float, float]) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    ax, ay, az = axis
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length <= 1e-9:
        raise ValueError("Zero-length frustum axis")
    ux, uy, uz = ax / length, ay / length, az / length
    ref = (1.0, 0.0, 0.0) if abs(ux) < 0.9 else (0.0, 1.0, 0.0)
    vx = uy * ref[2] - uz * ref[1]
    vy = uz * ref[0] - ux * ref[2]
    vz = ux * ref[1] - uy * ref[0]
    vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / vlen, vy / vlen, vz / vlen
    wx = uy * vz - uz * vy
    wy = uz * vx - ux * vz
    wz = ux * vy - uy * vx
    return (ux, uy, uz), (vx, vy, vz), (wx, wy, wz)


def build_frustum_triangles(
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    radius1: float,
    radius2: float,
    sides: int = FRUSTUM_SIDES,
) -> bytes:
    """Build a watertight CHITUBOX 16-gon closed frustum (60 outward tris = 2160 bytes)."""
    if radius1 < 0 or radius2 < 0 or sides < 3:
        raise ValueError("Invalid frustum parameters")
    axis = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
    _, v, w = _build_orthonormal_basis(axis)
    ring1 = []
    ring2 = []
    for i in range(sides):
        theta = 2.0 * math.pi * i / sides
        c, s = math.cos(theta), math.sin(theta)
        dx = c * v[0] + s * w[0]
        dy = c * v[1] + s * w[1]
        dz = c * v[2] + s * w[2]
        ring1.append((p1[0] + radius1 * dx, p1[1] + radius1 * dy, p1[2] + radius1 * dz))
        ring2.append((p2[0] + radius2 * dx, p2[1] + radius2 * dy, p2[2] + radius2 * dz))

    out = bytearray()

    def emit_tri(
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
    ) -> None:
        out.extend(struct.pack("<9f", a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]))

    for i in range(sides):
        j = (i + 1) % sides
        emit_tri(ring1[i], ring1[j], ring2[j])
        emit_tri(ring1[i], ring2[j], ring2[i])

    for i in range(1, sides - 1):
        emit_tri(ring1[0], ring1[i + 1], ring1[i])

    for i in range(1, sides - 1):
        emit_tri(ring2[0], ring2[i], ring2[i + 1])

    return bytes(out)


def translate_triangle_mesh(data: bytes, dx: float, dy: float, dz: float) -> bytes:
    if len(data) % 36 != 0:
        raise ValueError(f"Unexpected baked mesh byte length (not multiple of 36): {len(data)}")
    if not data:
        return b""
    arr = np.frombuffer(data, dtype="<f4").reshape(-1, 3).copy()
    arr[:, 0] += np.float32(dx)
    arr[:, 1] += np.float32(dy)
    arr[:, 2] += np.float32(dz)
    return arr.tobytes()


def transform_sphere_mesh(
    data: bytes,
    old_center: tuple[float, float, float],
    old_radius: float,
    new_center: tuple[float, float, float],
    new_radius: float,
) -> bytes:
    """Reposition and scale a baked ``sub=9`` knot sphere mesh cleanly."""
    if len(data) % 36 != 0 or old_radius <= 1e-6 or new_radius <= 1e-6:
        raise ValueError("Invalid sphere mesh transform parameters")
    arr = np.frombuffer(data, dtype="<f4").reshape(-1, 3).astype(np.float64)
    scale = new_radius / old_radius
    oc = np.array(old_center, dtype=np.float64)
    nc = np.array(new_center, dtype=np.float64)
    out = (arr - oc) * scale + nc
    return out.astype("<f4").tobytes()


def read_model_triangles(path: str | Path) -> tuple[np.ndarray, float]:
    """Read posed model triangles ``(F, 3, 3) float64`` and plate base Z from a .chitubox file."""
    buf = Path(path).read_bytes()
    lay = locate(buf)
    if lay.model_geo_bytes == 0 or lay.model_geo_bytes % 36 != 0:
        raise ValueError(f"Unexpected model geometry byte length: {lay.model_geo_bytes}")
    mblob = buf[lay.model_geo_start : lay.model_geo_start + lay.model_geo_bytes]
    tris = np.frombuffer(mblob, dtype="<f4").reshape(-1, 3, 3).astype(np.float64)
    recs = list(iter_records(buf, lay))
    base_zs = [r.bot_z for r in recs if r.sub == 4]
    plate_z = float(min(base_zs)) if base_zs else float(tris[:, :, 2].min() - 4.0)
    return tris, plate_z


def export_chitubox_to_stl(
    chitubox_path: str | Path,
    out_stl_path: str | Path,
    *,
    z_zero_plate: bool = True,
) -> dict[str, int | str]:
    """Export the exact combined model + baked support/truss/raft mesh from .chitubox to binary STL."""
    from .stl import write_stl_triangles

    buf = Path(chitubox_path).read_bytes()
    lay = locate(buf)
    parts: list[np.ndarray] = []

    if lay.model_geo_bytes > 0 and lay.model_geo_bytes % 36 == 0:
        mblob = buf[lay.model_geo_start : lay.model_geo_start + lay.model_geo_bytes]
        parts.append(np.frombuffer(mblob, dtype="<f4").reshape(-1, 3, 3).copy())

    for rec in iter_records(buf, lay):
        if rec.geo_bytes > 0 and rec.geo_bytes % 36 == 0 and rec.geo_ptr > 0:
            chunk = buf[rec.geo_ptr : rec.geo_ptr + rec.geo_bytes]
            parts.append(np.frombuffer(chunk, dtype="<f4").reshape(-1, 3, 3).copy())

    if not parts:
        raise ValueError(f"No triangle geometry found in {chitubox_path}")
    combined = np.concatenate(parts, axis=0)
    if z_zero_plate:
        z_min = float(combined[:, :, 2].min())
        combined[:, :, 2] -= np.float32(z_min)

    return write_stl_triangles(
        out_stl_path,
        combined,
        header_text=f"mini-support v0.7.5 supported STL from {Path(chitubox_path).name}",
    )


@dataclass(frozen=True)
class StandaloneSupportTemplate:
    records: tuple[bytes, ...]
    geometry_chunks: tuple[bytes, ...]
    contact_xyz: tuple[float, float, float]
    knee_xyz: tuple[float, float, float]
    knot_radius: float
    base_top_z: float
    base_bot_z: float
    raft_xy: tuple[float, float]

    @classmethod
    def from_pair(cls, base_path: str | Path, template_path: str | Path) -> "StandaloneSupportTemplate":
        base_buf = Path(base_path).read_bytes()
        tpl_buf = Path(template_path).read_bytes()
        bi = locate(base_buf)
        ti = locate(tpl_buf)
        added = ti.record_count - bi.record_count
        if added != len(STANDALONE_CHAIN):
            raise ValueError(
                f"Template must contain exactly {len(STANDALONE_CHAIN)} extra records; found +{added}"
            )
        new_start = ti.support_base + bi.record_count * RECORD_SIZE
        raw_records: list[bytes] = []
        subs: list[int] = []
        chunks: list[bytes] = []
        for i in range(added):
            off = new_start + i * RECORD_SIZE
            rec = bytes(tpl_buf[off : off + RECORD_SIZE])
            if _u32(rec, 0) != TAG:
                raise ValueError(f"Template record #{i} missing TAG")
            sub = _u32(rec, 4)
            subs.append(sub)
            raw_records.append(rec)
            gptr, gbytes = _u32(rec, 40), _u32(rec, 44)
            if gbytes == 0:
                chunks.append(b"")
            else:
                if gptr <= 0 or gptr + gbytes > len(tpl_buf):
                    raise ValueError(f"Template record #{i} invalid geo pointer")
                chunks.append(bytes(tpl_buf[gptr : gptr + gbytes]))
        if tuple(subs) != STANDALONE_CHAIN:
            raise ValueError(f"Unexpected template chain {subs}; expected {STANDALONE_CHAIN}")
        tip, knot, pillar, base = raw_records[0], raw_records[1], raw_records[2], raw_records[3]
        contact = (_f32(tip, 8), _f32(tip, 12), _f32(tip, 16))
        knee = (_f32(pillar, 8), _f32(pillar, 12), _f32(pillar, 16))
        knot_r = _f32(knot, 32)
        base_top_z = _f32(base, 16)
        base_bot_z = _f32(base, 28)
        raft_xy = (_f32(base, 20), _f32(base, 24))
        return cls(
            tuple(raw_records),
            tuple(chunks),
            contact,
            knee,
            knot_r,
            base_top_z,
            base_bot_z,
            raft_xy,
        )

    @classmethod
    def from_bundled(cls, assets_dir: Path | None = None) -> "StandaloneSupportTemplate":
        """Load the self-contained 112 KB CHITUBOX support template bundled with mini-support."""
        root = assets_dir or ASSETS_DIR
        meta = json.loads((root / "chitubox_tpl_meta.json").read_text(encoding="utf-8"))
        blob = (root / "chitubox_support_tpl.bin").read_bytes()
        raw_records = tuple(blob[off : off + sz] for off, sz in meta["record_spans"])
        chunks = tuple(blob[off : off + sz] for off, sz in meta["geo_spans"])
        return cls(
            raw_records,
            chunks,
            tuple(meta["contact_xyz"]),
            tuple(meta["knee_xyz"]),
            float(meta["knot_radius"]),
            float(meta["base_top_z"]),
            float(meta["base_bot_z"]),
            tuple(meta["raft_xy"]),
        )


def write_chitubox_from_triangles(
    out_path: str | Path,
    model_triangles: np.ndarray,
    model_name: str,
    specs: Sequence[NewSupportSpec],
    braces: Sequence[BraceSpec] = (),
    *,
    z_lift_mm: float = 5.0,
    assets_dir: Path | None = None,
) -> dict[str, int | str]:
    """Build a native .chitubox project directly from centered triangles using bundled assets."""
    target = Path(out_path).resolve()
    if target.exists():
        raise FileExistsError(f"Copy-on-write requires a new output path: {target}")
    if not specs:
        raise ValueError("Refusing to write zero supports")
    tris = np.asarray(model_triangles, dtype="<f4")
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValueError("Expected non-empty (F, 3, 3) triangles")

    root = assets_dir or ASSETS_DIR
    meta = json.loads((root / "chitubox_tpl_meta.json").read_text(encoding="utf-8"))
    lay = meta["layout"]
    prefix = bytearray((root / "chitubox_prefix.bin").read_bytes())
    tpl = StandaloneSupportTemplate.from_bundled(root)

    # Update filename, Z-lift, support/raft bbox.
    rb = int(lay["record_base"])
    tail = int(lay["tail"])
    sp_ptr = int(lay["support_ptr"])
    sp_base = int(lay["support_base"])

    name_bytes = model_name.encode("utf-8", errors="ignore")[:255]
    prefix[rb : rb + 256] = name_bytes + b"\x00" * (256 - len(name_bytes))
    _set_f32(prefix, tail + 8, float(z_lift_mm))

    min_z = float(tris[:, :, 2].min())
    base_bot_z = min_z - (float(z_lift_mm) - 1.0)

    items = [_materialize_standalone(tpl, sp, base_bot_z) for sp in specs]
    for br in braces:
        items.append(_materialize_brace(tpl, br))

    xs = [sp.knee_xyz[0] if sp.knee_xyz is not None else sp.contact_xyz[0] for sp in specs]
    ys = [sp.knee_xyz[1] if sp.knee_xyz is not None else sp.contact_xyz[1] for sp in specs]
    pad = 2.5
    _set_f32(prefix, sp_ptr + 416, min(xs) - pad)
    _set_f32(prefix, sp_ptr + 420, max(xs) + pad)
    _set_f32(prefix, sp_ptr + 424, min(ys) - pad)
    _set_f32(prefix, sp_ptr + 428, max(ys) + pad)
    _set_f32(prefix, sp_ptr + 432, 1.0)

    new_count = sum(len(recs) for recs, _ in items)
    cursor = sp_base + new_count * RECORD_SIZE
    rec_blobs: list[bytes] = []
    geo_blobs: list[bytes] = []
    for recs, chunks in items:
        for rec, chunk in zip(recs, chunks):
            _set_u32(rec, 40, cursor if chunk else 0)
            _set_u32(rec, 44, len(chunk))
            cursor += len(chunk)
            rec_blobs.append(bytes(rec))
            geo_blobs.append(chunk)

    model_blob = tris.tobytes()
    _set_u32(prefix, sp_ptr, new_count)
    _set_u32(prefix, tail + 16, cursor)
    _set_u32(prefix, tail + 20, len(model_blob))

    result = bytes(prefix) + b"".join(rec_blobs) + b"".join(geo_blobs) + model_blob
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(result)

    return {
        "output": str(target),
        "new_record_count": new_count,
        "inserted_records": new_count,
        "inserted_geo_bytes": sum(len(b) for b in geo_blobs),
        "model_bytes": len(model_blob),
        "output_sha256": hashlib.sha256(result).hexdigest(),
    }


@dataclass(frozen=True)
class NewSupportSpec:
    """Parameters for one standalone 6/7-record CHITUBOX support (radii in mm!)."""

    contact_xyz: tuple[float, float, float]
    tip_radius: float                     # param_a on sub=1 (radius = diameter / 2)
    tip_upper_radius: float               # param_b on sub=1
    pillar_radius: float                  # param_a/b on sub=3
    base_top_radius: float | None = None  # defaults to pillar_radius
    base_bot_radius: float = 1.10         # foot radius on build plate
    base_z: float | None = None           # plate Z (defaults to project base_bot_z)
    knee_xyz: tuple[float, float, float] | None = None
    standoff_xyz: tuple[float, float, float] | None = None
    standoff_radius: float | None = None
    penetration_mm: float | None = None  # already applied to contact_xyz
    max_sub1_length_mm: float = 2.20


@dataclass(frozen=True)
class BraceSpec:
    """Diagonal truss brace OR model-to-model mini-support bridge (1 native sub=3 record + 2160B frustum)."""

    p1: tuple[float, float, float]
    p2: tuple[float, float, float]
    radius: float = 0.35          # radius at p1 (mm)
    radius2: float | None = None  # optional radius at p2 (defaults to radius)
    kind: str = "brace"           # "brace" | "mini_bridge"


def _materialize_brace(
    template: StandaloneSupportTemplate, spec: BraceSpec
) -> tuple[list[bytearray], list[bytes]]:
    """Build native CHITUBOX sub=3 frustum record(s) + watertight 16-gon frustum cache.

    For ``kind == 'mini_bridge'``, builds a clean double-ended slender needle bridge
    (top fine tip -> 0.50 mm mid shaft -> bottom fine tip) so both ends snap off cleanly
    without leaving a fat welded lump on the lower model surface.
    """
    r1 = float(spec.radius)
    r2 = r1 if spec.radius2 is None else float(spec.radius2)
    if spec.kind == "mini_bridge":
        p1 = np.array(spec.p1, dtype=np.float64)
        p2 = np.array(spec.p2, dtype=np.float64)
        vec = p2 - p1
        dist = float(np.linalg.norm(vec))
        if dist >= 0.6:
            u = vec / dist
            r_mid = max(r1 * 1.5, r2 * 1.5, 0.25)
            recs: list[bytearray] = []
            chunks: list[bytes] = []

            def _seg(a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> None:
                rec = bytearray(template.records[2])
                _set_f32(rec, 8, float(a[0])); _set_f32(rec, 12, float(a[1])); _set_f32(rec, 16, float(a[2]))
                _set_f32(rec, 20, float(b[0])); _set_f32(rec, 24, float(b[1])); _set_f32(rec, 28, float(b[2]))
                _set_f32(rec, 32, float(ra)); _set_f32(rec, 36, float(rb))
                recs.append(rec)
                chunks.append(
                    build_frustum_triangles(
                        (float(a[0]), float(a[1]), float(a[2])),
                        (float(b[0]), float(b[1]), float(b[2])),
                        float(ra),
                        float(rb),
                    )
                )

            if dist <= 2.4:
                mid = 0.5 * (p1 + p2)
                _seg(p1, mid, r1, r_mid)
                _seg(mid, p2, r_mid, r2)
            else:
                cone_l = min(1.2, dist * 0.35)
                m1 = p1 + u * cone_l
                m2 = p2 - u * cone_l
                _seg(p1, m1, r1, r_mid)
                _seg(m1, m2, r_mid, r_mid)
                _seg(m2, p2, r_mid, r2)
            return recs, chunks

    rec = bytearray(template.records[2])  # sub=3 template record (zero extra bytes)
    _set_f32(rec, 8, spec.p1[0]); _set_f32(rec, 12, spec.p1[1]); _set_f32(rec, 16, spec.p1[2])
    _set_f32(rec, 20, spec.p2[0]); _set_f32(rec, 24, spec.p2[1]); _set_f32(rec, 28, spec.p2[2])
    _set_f32(rec, 32, r1); _set_f32(rec, 36, r2)
    chunk = build_frustum_triangles(spec.p1, spec.p2, r1, r2)
    return [rec], [chunk]


def dogleg_ends(contact, bend, knee):
    """Return the overlapping cap centers used by both router and writer."""
    a, b, k = (np.asarray(x, dtype=float) for x in (contact, bend, knee))
    u, v = b - a, k - b
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-6:
        raise ValueError("Degenerate dogleg")
    return b + 0.08 * u / np.linalg.norm(u), b - 0.05 * v / np.linalg.norm(v)


@dataclass(frozen=True)
class SupportPath:
    tip_end: tuple
    arm_start: tuple | None
    neck: float
    length: float

    @classmethod
    def resolve(cls, spec, knee=None):
        a = np.asarray(spec.contact_xyz, float)
        k = np.asarray(spec.knee_xyz if knee is None else knee, float)
        limit = min(2.2, spec.max_sub1_length_mm)
        if not (0 < spec.tip_radius < spec.tip_upper_radius <= spec.pillar_radius and limit > .08):
            raise ValueError("Invalid taper or tip length")
        bend = spec.standoff_xyz
        length = np.linalg.norm(k-a)
        if bend is None and length > limit - 1e-5:
            bend = a + (k-a) * ((min(1.6, limit-1e-5)-.08)/length)
        end, start, neck = k, None, spec.tip_upper_radius
        if bend is not None:
            end, start = dogleg_ends(a, bend, k)
            neck = spec.standoff_radius if spec.standoff_radius is not None else (
                spec.tip_radius + .8*(spec.tip_upper_radius-spec.tip_radius))
            if not spec.tip_radius < neck <= spec.tip_upper_radius:
                raise ValueError("Non-monotonic neck")
        actual = math.dist(a, end)
        if not 0 < actual <= limit or math.dist(a.astype("f"), end.astype("f")) > limit:
            raise ValueError("Invalid sub=1 length including overlap")
        return cls(tuple(end), None if start is None else tuple(start), neck, actual)


def _materialize_standalone(
    template: StandaloneSupportTemplate,
    spec: NewSupportSpec,
    default_base_z: float,
) -> tuple[list[bytearray], list[bytes]]:
    """Build a six- or seven-record chain + synchronized watertight caches for one support."""
    cx, cy, cz = map(float, spec.contact_xyz)
    if spec.knee_xyz is not None:
        kx, ky, kz = map(float, spec.knee_xyz)
    else:
        # Preserve template's contact -> knee vector if caller omitted knee_xyz.
        kx = cx + (template.knee_xyz[0] - template.contact_xyz[0])
        ky = cy + (template.knee_xyz[1] - template.contact_xyz[1])
        kz = cz + (template.knee_xyz[2] - template.contact_xyz[2])

    base_bot_z = default_base_z if spec.base_z is None else float(spec.base_z)
    base_height = max(0.4, template.base_top_z - template.base_bot_z)
    base_top_z = base_bot_z + base_height
    if spec.knee_xyz is not None and kz < base_top_z + 0.15:
        raise ValueError("Explicit knee too low for template base")
    if kz < base_top_z + 0.15:
        kz = min(cz - 0.15, base_top_z + 0.15)
        if kz < base_bot_z + 0.10:
            kz = base_bot_z + 0.10
            base_top_z = base_bot_z + 0.05

    tip_r = float(spec.tip_radius)
    tip_up_r = float(spec.tip_upper_radius)
    pil_r = float(spec.pillar_radius)
    knot_r = max(tip_up_r, pil_r) * 1.04
    base_top_r = pil_r if spec.base_top_radius is None else float(spec.base_top_radius)
    base_bot_r = float(spec.base_bot_radius)

    new_recs = [bytearray(r) for r in template.records]
    chunks: list[bytes] = [b""] * 6

    # [0] sub=1 Tip frustum (contact -> knee)
    r0 = new_recs[0]
    _set_f32(r0, 8, cx); _set_f32(r0, 12, cy); _set_f32(r0, 16, cz)
    path = SupportPath.resolve(spec, (kx, ky, kz))
    tip_end, end_r = path.tip_end, path.neck
    if path.arm_start is not None:
        leg = BraceSpec(path.arm_start, (kx, ky, kz), end_r, tip_up_r)
    for offset, value in zip((20, 24, 28, 32, 36), (*tip_end, tip_r, end_r)):
        _set_f32(r0, offset, value)
    chunks[0] = build_frustum_triangles((cx, cy, cz), tip_end, tip_r, end_r)

    # [1] sub=9 Knot sphere centered at knee
    r1 = new_recs[1]
    _set_f32(r1, 8, kx); _set_f32(r1, 12, ky); _set_f32(r1, 16, kz + knot_r)
    _set_f32(r1, 20, kx); _set_f32(r1, 24, ky); _set_f32(r1, 28, kz - knot_r)
    _set_f32(r1, 32, knot_r); _set_f32(r1, 36, knot_r)
    chunks[1] = transform_sphere_mesh(
        template.geometry_chunks[1],
        template.knee_xyz,
        template.knot_radius,
        (kx, ky, kz),
        knot_r,
    )

    # [2] sub=3 Vertical pillar (knee -> base_top_z)
    r2 = new_recs[2]
    _set_f32(r2, 8, kx); _set_f32(r2, 12, ky); _set_f32(r2, 16, kz)
    _set_f32(r2, 20, kx); _set_f32(r2, 24, ky); _set_f32(r2, 28, base_top_z)
    _set_f32(r2, 32, pil_r); _set_f32(r2, 36, pil_r)
    chunks[2] = build_frustum_triangles((kx, ky, kz), (kx, ky, base_top_z), pil_r, pil_r)

    # [3] sub=4 Foot frustum (base_top_z -> base_bot_z)
    r3 = new_recs[3]
    _set_f32(r3, 8, kx); _set_f32(r3, 12, ky); _set_f32(r3, 16, base_top_z)
    _set_f32(r3, 20, kx); _set_f32(r3, 24, ky); _set_f32(r3, 28, base_bot_z)
    _set_f32(r3, 32, base_top_r); _set_f32(r3, 36, base_bot_r)
    chunks[3] = build_frustum_triangles(
        (kx, ky, base_top_z), (kx, ky, base_bot_z), base_top_r, base_bot_r
    )

    # [4] & [5] sub=6 Raft pad records — shift in XY ONLY (and dz if base_z differs from template)
    dx_raft = kx - template.raft_xy[0]
    dy_raft = ky - template.raft_xy[1]
    dz_raft = base_bot_z - template.base_bot_z

    r4 = new_recs[4]
    _set_f32(r4, 8, kx); _set_f32(r4, 12, ky)
    _set_f32(r4, 20, kx); _set_f32(r4, 24, ky)
    # Collapse bridge strip neatly to local disc footprint (no stray bridges across model).
    chunks[4] = translate_triangle_mesh(template.geometry_chunks[4], dx_raft, dy_raft, dz_raft) if False else b""

    r5 = new_recs[5]
    _set_f32(r5, 8, kx); _set_f32(r5, 12, ky)
    _set_f32(r5, 20, kx); _set_f32(r5, 24, ky)
    chunks[5] = translate_triangle_mesh(template.geometry_chunks[5], dx_raft, dy_raft, dz_raft)

    if path.arm_start is not None:
        new_recs[1:1], chunks[1:1] = _materialize_brace(template, leg)
    return new_recs, chunks


class ChituboxEditor:
    """Copy-on-write CHITUBOX editor with mandatory cache sync (verified in Pro)."""

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path).resolve()
        raw = self.source_path.read_bytes()
        self._source_sha256 = hashlib.sha256(raw).hexdigest()
        self._buf = bytearray(raw)
        self.layout: ChituboxLayout = locate(self._buf)
        self._records: list[SupportRecord] = list(iter_records(self._buf, self.layout))
        base_zs = [r.bot_z for r in self._records if r.sub == 4]
        self.default_base_z = float(min(base_zs)) if base_zs else -17.607
        self._pending_inserts: list[tuple[list[bytearray], list[bytes]]] = []
        self._replace_all: list[tuple[list[bytearray], list[bytes]]] | None = None

    @property
    def records(self) -> list[SupportRecord]:
        return list(self._records)

    def resize_record(
        self,
        record_index: int,
        *,
        param_a: float | None = None,
        param_b: float | None = None,
        sync_cache: bool = True,
        allow_non_standalone: bool = False,
    ) -> None:
        """Modify radius param_a / param_b on a tip/pillar/base record and rebuild cache."""
        if not sync_cache:
            raise ValueError(
                "sync_cache=False is disabled: CHITUBOX Pro verified to slice from baked mesh cache."
            )
        if not (0 <= record_index < len(self._records)):
            raise IndexError(f"Record index out of range: {record_index}")
        rec = self._records[record_index]
        if rec.sub not in (1, 3, 4) and not allow_non_standalone:
            raise ValueError(
                f"Refusing to resize record {record_index} with locked/unsupported sub={rec.sub}"
            )
        for val in (param_a, param_b):
            if val is not None and (not math.isfinite(val) or val <= 0):
                raise ValueError(f"Radius parameter must be positive finite; got {val}")

        off = rec.offset
        new_a = rec.param_a if param_a is None else float(param_a)
        new_b = rec.param_b if param_b is None else float(param_b)
        _set_f32(self._buf, off + 32, new_a)
        _set_f32(self._buf, off + 36, new_b)

        if rec.sub in (1, 3, 4) and rec.geo_bytes == EXPECTED_FRUSTUM_BYTES:
            mesh = build_frustum_triangles(
                (rec.x, rec.y, rec.top_z),
                (rec.x2, rec.y2, rec.bot_z),
                new_a,
                new_b,
                sides=FRUSTUM_SIDES,
            )
            self._buf[rec.geo_ptr : rec.geo_ptr + rec.geo_bytes] = mesh
        elif rec.geo_bytes not in (0, EXPECTED_FRUSTUM_BYTES):
            raise ValueError(
                f"Cannot safely sync baked cache of length {rec.geo_bytes} on record {record_index}"
            )

        self._records[record_index] = SupportRecord(
            index=rec.index,
            offset=rec.offset,
            sub=rec.sub,
            x=rec.x,
            y=rec.y,
            top_z=rec.top_z,
            x2=rec.x2,
            y2=rec.y2,
            bot_z=rec.bot_z,
            param_a=new_a,
            param_b=new_b,
            geo_ptr=rec.geo_ptr,
            geo_bytes=rec.geo_bytes,
        )

    def insert_standalone_support(
        self,
        template: StandaloneSupportTemplate,
        spec: NewSupportSpec,
        *,
        sync_cache: bool = True,
    ) -> None:
        if not sync_cache:
            raise ValueError("sync_cache=True is mandatory for CHITUBOX Pro.")
        item = _materialize_standalone(template, spec, self.default_base_z)
        self._pending_inserts.append(item)

    def replace_all_supports(
        self,
        template: StandaloneSupportTemplate,
        specs: Sequence[NewSupportSpec],
        braces: Sequence[BraceSpec] = (),
    ) -> None:
        """Replace the project's entire support block with standalone supports + optional sub=3 struts."""
        if not specs:
            raise ValueError("Refusing to write zero supports")
        items = [_materialize_standalone(template, sp, self.default_base_z) for sp in specs]
        for br in braces:
            items.append(_materialize_brace(template, br))
        self._replace_all = items
        self._pending_inserts.clear()

    def replace_model_and_supports(
        self,
        template: StandaloneSupportTemplate,
        model_triangles: np.ndarray,
        model_name: str,
        specs: Sequence[NewSupportSpec],
        braces: Sequence[BraceSpec] = (),
        *,
        z_lift_mm: float = 5.0,
    ) -> None:
        """Replace BOTH the model mesh (centered at origin) and all supports from a raw STL."""
        if not specs:
            raise ValueError("Refusing to write zero supports")
        tris = np.asarray(model_triangles, dtype="<f4")
        if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
            raise ValueError("Expected non-empty (F, 3, 3) triangles")

        # Update model filename (256-byte null-padded field at record_base).
        lay = self.layout
        name_bytes = model_name.encode("utf-8", errors="ignore")[:255]
        self._buf[lay.record_base : lay.record_base + 256] = name_bytes + b"\x00" * (256 - len(name_bytes))
        # Update Z-lift height at tail + 8.
        _set_f32(self._buf, lay.tail + 8, float(z_lift_mm))

        # Compute base_bot_z = model_min_z - (z_lift_mm - 1.0) so 1.0 mm raft sits flush on Z=0 plate.
        min_z = float(tris[:, :, 2].min())
        base_bot_z = min_z - (float(z_lift_mm) - 1.0)
        self.default_base_z = base_bot_z

        items = [_materialize_standalone(template, sp, base_bot_z) for sp in specs]
        for br in braces:
            items.append(_materialize_brace(template, br))
        self._replace_all = items
        self._pending_inserts.clear()

        # Update support/raft XY bbox at support_ptr + 416..432.
        xs = [sp.knee_xyz[0] if sp.knee_xyz is not None else sp.contact_xyz[0] for sp in specs]
        ys = [sp.knee_xyz[1] if sp.knee_xyz is not None else sp.contact_xyz[1] for sp in specs]
        pad = 2.5
        _set_f32(self._buf, lay.support_ptr + 416, min(xs) - pad)
        _set_f32(self._buf, lay.support_ptr + 420, max(xs) + pad)
        _set_f32(self._buf, lay.support_ptr + 424, min(ys) - pad)
        _set_f32(self._buf, lay.support_ptr + 428, max(ys) + pad)
        _set_f32(self._buf, lay.support_ptr + 432, 1.0)

        self._custom_model_blob: bytes | None = tris.tobytes()

    def save(self, out_path: str | Path) -> dict[str, int | str]:
        """Serialize strictly to a new file (refuses overwriting source or existing path)."""
        target = Path(out_path).resolve()
        if target == self.source_path or target.exists():
            raise FileExistsError(f"Copy-on-write requires a new output path: {target}")
        if hashlib.sha256(self.source_path.read_bytes()).hexdigest() != self._source_sha256:
            raise ValueError("Source .chitubox changed on disk since open")

        lay = self.layout
        custom_model = getattr(self, "_custom_model_blob", None)
        model_geometry = custom_model if custom_model is not None else bytes(self._buf[lay.model_geo_start:])

        if self._replace_all is not None:
            prefix = bytearray(self._buf[:lay.support_base])
            new_count = sum(len(recs) for recs, _ in self._replace_all)
            new_rec_end = lay.support_base + new_count * RECORD_SIZE
            cursor = new_rec_end
            rec_blobs: list[bytes] = []
            geo_blobs: list[bytes] = []
            for recs, chunks in self._replace_all:
                for rec, chunk in zip(recs, chunks):
                    _set_u32(rec, 40, cursor if chunk else 0)
                    _set_u32(rec, 44, len(chunk))
                    cursor += len(chunk)
                    rec_blobs.append(bytes(rec))
                    geo_blobs.append(chunk)
            _set_u32(prefix, lay.support_ptr, new_count)
            _set_u32(prefix, lay.tail + 16, cursor)
            _set_u32(prefix, lay.tail + 20, len(model_geometry))
            result = bytes(prefix) + b"".join(rec_blobs) + b"".join(geo_blobs) + model_geometry
            inserted_records = new_count
            inserted_geo_bytes = sum(len(b) for b in geo_blobs)
        else:
            inserted_records = sum(len(recs) for recs, _ in self._pending_inserts)
            inserted_record_bytes = inserted_records * RECORD_SIZE
            prefix = bytearray(self._buf[:lay.record_end])
            old_baked_support = bytes(self._buf[lay.record_end:lay.model_geo_start])
            if inserted_record_bytes > 0:
                for idx in range(lay.record_count):
                    off = lay.support_base + idx * RECORD_SIZE
                    old_ptr = _u32(prefix, off + 40)
                    if old_ptr != 0:
                        _set_u32(prefix, off + 40, old_ptr + inserted_record_bytes)
            cursor = lay.model_geo_start + inserted_record_bytes
            rec_blobs = []
            geo_blobs = []
            for recs, chunks in self._pending_inserts:
                for rec, chunk in zip(recs, chunks):
                    _set_u32(rec, 40, cursor if chunk else 0)
                    _set_u32(rec, 44, len(chunk))
                    cursor += len(chunk)
                    rec_blobs.append(bytes(rec))
                    geo_blobs.append(chunk)
            new_count = lay.record_count + inserted_records
            _set_u32(prefix, lay.support_ptr, new_count)
            _set_u32(prefix, lay.tail + 16, cursor)
            result = (
                bytes(prefix)
                + b"".join(rec_blobs)
                + old_baked_support
                + b"".join(geo_blobs)
                + model_geometry
            )
            inserted_geo_bytes = sum(len(b) for b in geo_blobs)

        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(result)

        return {
            "output": str(target),
            "old_record_count": lay.record_count,
            "new_record_count": new_count,
            "inserted_records": inserted_records,
            "inserted_geo_bytes": inserted_geo_bytes,
            "output_sha256": hashlib.sha256(result).hexdigest(),
        }
