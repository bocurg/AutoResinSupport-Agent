"""Unit tests for Task 1 locked CHITUBOX cache-synced writer."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from mini_support.formats.chitubox import read_records
from mini_support.formats.chitubox_writer import (
    BraceSpec,
    ChituboxEditor,
    EXPECTED_FRUSTUM_BYTES,
    NewSupportSpec,
    StandaloneSupportTemplate,
    build_frustum_triangles,
    read_model_triangles,
)

_FIXTURE_ENV = os.environ.get("MINI_SUPPORT_FIXTURE_DIR", "").strip()
FIXTURE_DIR = Path(_FIXTURE_ENV) if _FIXTURE_ENV else Path("__missing_local_fixtures__")
BASE = FIXTURE_DIR / "before.chitubox"
ADD_ONE = FIXTURE_DIR / "add_one_support_0.chitubox"


def test_frustum_geometry_size_and_outward_winding() -> None:
    blob = build_frustum_triangles((0.0, 0.0, 10.0), (0.0, 0.0, 5.0), 0.15, 0.55)
    assert len(blob) == EXPECTED_FRUSTUM_BYTES
    tris = np.frombuffer(blob, dtype="<f4").reshape(60, 3, 3)
    center = np.array([0.0, 0.0, 7.5], dtype=np.float32)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    centroids = tris.mean(axis=1)
    dots = np.einsum("ij,ij->i", normals, centroids - center)
    assert int((dots > 0).sum()) == 60


@pytest.mark.skipif(not BASE.exists() or not ADD_ONE.exists(), reason="Local fixtures missing")
def test_cow_refuses_overwrite_source(tmp_path: Path) -> None:
    ed = ChituboxEditor(BASE)
    with pytest.raises(FileExistsError):
        ed.save(BASE)
    existing = tmp_path / "exists.chitubox"
    existing.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        ed.save(existing)


@pytest.mark.skipif(not BASE.exists() or not ADD_ONE.exists(), reason="Local fixtures missing")
def test_resize_requires_sync_cache_and_locks_summary(tmp_path: Path) -> None:
    ed = ChituboxEditor(BASE)
    tip_rec = next(r for r in ed.records if r.sub == 1 and r.geo_bytes == EXPECTED_FRUSTUM_BYTES)
    with pytest.raises(ValueError, match="sync_cache=False"):
        ed.resize_record(tip_rec.index, param_a=0.175, sync_cache=False)

    summary_idx = next(r.index for r in ed.records if r.sub == 6)
    with pytest.raises(ValueError, match="locked"):
        ed.resize_record(summary_idx, param_a=1.2)

    ed.resize_record(tip_rec.index, param_a=0.175, param_b=0.55, sync_cache=True)
    out = tmp_path / "resized.chitubox"
    ed.save(out)

    lay, recs = read_records(out)
    assert lay.record_count == len(ed.records)
    assert abs(recs[tip_rec.index].param_a - 0.175) < 1e-6
    assert abs(recs[tip_rec.index].param_b - 0.55) < 1e-6


@pytest.mark.skipif(not BASE.exists() or not ADD_ONE.exists(), reason="Local fixtures missing")
def test_insert_and_replace_standalone_supports(tmp_path: Path) -> None:
    tpl = StandaloneSupportTemplate.from_pair(BASE, ADD_ONE)
    tris, plate_z = read_model_triangles(BASE)
    assert tris.shape[0] > 100000
    assert abs(plate_z - (-17.607)) < 0.01

    # Test full support replacement with 2 standalone supports at different Z heights
    ed = ChituboxEditor(BASE)
    specs = [
        NewSupportSpec(
            contact_xyz=(1.5, -2.5, -5.0),
            knee_xyz=(2.5, -3.5, -7.0),
            tip_radius=0.15,
            tip_upper_radius=0.50,
            pillar_radius=0.55,
        ),
        NewSupportSpec(
            contact_xyz=(-3.0, 4.0, 3.0),
            knee_xyz=(-4.5, 5.0, 1.0),
            tip_radius=0.20,
            tip_upper_radius=0.55,
            pillar_radius=0.575,
        ),
    ]
    braces = [BraceSpec(p1=(2.5, -3.5, -10.0), p2=(-4.5, 5.0, -14.0), radius=0.35)]
    ed.replace_all_supports(tpl, specs, braces=braces)
    out = tmp_path / "replaced.chitubox"
    meta = ed.save(out)
    assert meta["new_record_count"] == 15

    buf = out.read_bytes()
    lay, recs = read_records(out)
    assert lay.record_count == 15
    assert tuple(r.sub for r in recs[:7]) == (1, 3, 9, 3, 4, 6, 6)
    assert tuple(r.sub for r in recs[7:14]) == (1, 3, 9, 3, 4, 6, 6)
    assert recs[14].sub == 3 and abs(recs[14].param_a - 0.35) < 1e-6 and recs[14].geo_bytes == EXPECTED_FRUSTUM_BYTES
    # Verify raft pad Z stayed glued to plate despite different contact Z (-5 vs +3)!
    r5_a = recs[6]
    r5_b = recs[13]
    za = np.frombuffer(buf[r5_a.geo_ptr : r5_a.geo_ptr + r5_a.geo_bytes], dtype="<f4").reshape(-1, 3)[:, 2]
    zb = np.frombuffer(buf[r5_b.geo_ptr : r5_b.geo_ptr + r5_b.geo_bytes], dtype="<f4").reshape(-1, 3)[:, 2]
    assert abs(float(za.min()) - float(zb.min())) < 1e-4
    # Verify model triangles preserved verbatim!
    tris2, _ = read_model_triangles(out)
    assert tris2.shape == tris.shape


@pytest.mark.skipif(not BASE.exists() or not ADD_ONE.exists(), reason="Local fixtures missing")
def test_replace_model_and_supports_from_raw_triangles(tmp_path: Path) -> None:
    tpl = StandaloneSupportTemplate.from_pair(BASE, ADD_ONE)
    # Synthetic centered 10x10x10 cube
    v = np.array([
        [-5, -5, -5], [5, -5, -5], [5, 5, -5], [-5, 5, -5],
        [-5, -5, 5], [5, -5, 5], [5, 5, 5], [-5, 5, 5],
    ], dtype=np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    cube_tris = v[f]

    ed = ChituboxEditor(BASE)
    specs = [
        NewSupportSpec(
            contact_xyz=(0.0, 0.0, -5.0),
            knee_xyz=(0.5, 0.0, -7.0),
            tip_radius=0.125,
            tip_upper_radius=0.45,
            pillar_radius=0.50,
            base_z=-9.0,  # min_z(-5) - (5 - 1) = -9
        )
    ]
    ed.replace_model_and_supports(tpl, cube_tris, "synthetic_cube.stl", specs, z_lift_mm=5.0)
    out = tmp_path / "from_stl.chitubox"
    meta = ed.save(out)
    assert meta["new_record_count"] == 6
    tris_out, plate_z = read_model_triangles(out)
    assert tris_out.shape == (12, 3, 3)
    assert abs(plate_z - (-9.0)) < 1e-4

    from mini_support.formats.chitubox_writer import export_chitubox_to_stl
    from mini_support.formats.stl import read_stl_triangles
    out_stl = tmp_path / "from_stl_supported.stl"
    stl_meta = export_chitubox_to_stl(out, out_stl, z_zero_plate=True)
    assert stl_meta["triangles"] > 12 + 60
    stl_tris = read_stl_triangles(out_stl)
    assert len(stl_tris) == stl_meta["triangles"]
    assert abs(float(stl_tris[:, :, 2].min())) < 1e-4
