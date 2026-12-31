"""DEC-001 routing, binary cache and post-route regression checks."""
import json
from dataclasses import replace

import numpy as np
import pytest

from mini_support.formats.chitubox import read_records
from mini_support.formats.chitubox_writer import (
    NewSupportSpec, StandaloneSupportTemplate, _materialize_standalone,
    write_chitubox_from_triangles,
)
from mini_support.generator import pipeline as pipe
from mini_support.generator.config import THIN_CONFIG
from mini_support.generator.mesh_ops import TriangleSoupEngine
from test_generator import _box_tris


def test_dogleg_binary_roundtrip(tmp_path):
    sp = NewSupportSpec((0, 0, 10), .11, .31, .45, base_z=0,
                        knee_xyz=(2, 0, 6), standoff_xyz=(0, 0, 9.1), standoff_radius=.16)
    path = tmp_path / "dogleg.chitubox"
    write_chitubox_from_triangles(path, _box_tris(0, 0, 11, 2, 2, 2), "cube", [sp])
    layout, records = read_records(path)
    assert layout.record_count == 7
    assert [r.sub for r in records] == [1, 3, 9, 3, 4, 6, 6]
    blob = path.read_bytes()
    a, b = records[:2]
    assert a.geo_bytes == b.geo_bytes == 2160
    assert b.geo_ptr == a.geo_ptr + a.geo_bytes
    def caps(r):
        mesh = np.frombuffer(blob, "<f4", 540, offset=r.geo_ptr).reshape(-1, 3)
        return np.unique(mesh, axis=0)
    np.testing.assert_allclose(caps(a)[:, 2].min(), 9.02, atol=1e-5)
    axis = np.subtract(sp.knee_xyz, sp.standoff_xyz)
    axis /= np.linalg.norm(axis)
    assert ((caps(b) - sp.standoff_xyz) @ axis).min() == pytest.approx(-.05, abs=2e-6)
    tpl = StandaloneSupportTemplate.from_bundled()
    for invalid in (replace(sp, knee_xyz=(2, 0, 1.1)), replace(sp, tip_radius=.18)):
        with pytest.raises(ValueError):
            _materialize_standalone(tpl, invalid, 0)


@pytest.mark.parametrize("z,thick,growth,rod,diam,depth", [
    (1, 3, 10, False, .36, .075), (12, 3, 6, False, .28, .060),
    (1, 3, 1, True, .24, .058), (12, 3, 1, False, .22, .050),
    (12, .5, None, False, .16, .040), (12, 1, None, False, .18, .040),
])
def test_grades(z, thick, growth, rod, diam, depth):
    c = pipe.SupportCandidate(np.array([0, 0, z]), np.array([0, 0, -1]),
                              "island" if growth else "thin_edge", thick,
                              area_growth_15=growth, rod=rod)
    assert pipe._grade_support(c, THIN_CONFIG, 0)[0] == diam
    assert c.penetration_mm == depth


@pytest.mark.parametrize("mode", ["single", "selective_dogleg"])
def test_rod_below_capacity_threshold(mode):
    specs, _, report = pipe.generate_deterministic_supports(
        _box_tris(0, 0, 12, 1, 1, 8), 0, tier="Thin", tip_mode=mode)
    json.dumps(report)
    assert report["island_audit"]["passed"] and not report["rod_gaps"]
    assert report["role_counts"]["rod"] == 2
    assert report["doglegs"] == (2 if mode == "selective_dogleg" else 0)
    assert all(s.tip_radius == .12 and s.penetration_mm == THIN_CONFIG.visible_body_depth for s in specs)
    z = sorted(s.contact_xyz[2] for s in specs)
    assert 1.5 <= z[1] - z[0] <= 2.5 and 3 <= z[2] - z[1] <= 3.8
    for s in specs:
        if s.standoff_xyz and mode == 'selective_dogleg':
            leg = np.subtract(s.knee_xyz, s.standoff_xyz)
            assert -leg[2] >= np.linalg.norm(leg[:2])
            assert s.contact_xyz[2] - s.standoff_xyz[2] >= .25


def test_failed_routes_never_count_as_capacity(monkeypatch):
    def blocked(*args, rejects, **kwargs):
        rejects["reject_column"] += 1
        return None, "blocked_skipped", None
    monkeypatch.setattr(pipe, "_route_one_elbow", blocked)
    specs, _, report = pipe.generate_deterministic_supports(
        _box_tris(0, 0, 10, 2, 2, 2), 0, config=replace(THIN_CONFIG, area_capacity_k=.001))
    assert not specs
    assert report["stability_checks"]["unresolved"][0]["capacity"]
    audit = report["island_audit"]
    assert not audit["passed"]
    assert audit["unanchored_islands"][0]["reject_column"] > 0
    assert audit["unanchored_islands"][0]["reject_bridge"] == 1


@pytest.mark.parametrize("height,count", [(7, 0), (10, 1), (21, 4)])
def test_clipped_bay_and_bottom_x(height, count):
    engine = TriangleSoupEngine(_box_tris(40, 40, 40, 1, 1, 1))
    stack = engine.analyze_layer_stack()
    specs = [NewSupportSpec((x, 0, height + 4), .11, .31, .45,
                            knee_xyz=(x, 0, height + 1.1)) for x in (0, 5)]
    braces, _ = pipe._generate_truss_braces(specs, engine, stack, 0, THIN_CONFIG)
    assert len(braces) == count
    for b in braces:
        vec = np.subtract(b.p2, b.p1)
        assert abs(vec[2]) >= 1.05 * np.linalg.norm(vec[:2])


@pytest.mark.parametrize("height,filtered", [(.06, 1), (.12, 0)])
def test_short_bump_vs_persistent_tooth(height, filtered):
    wall = _box_tris(0, 0, 10.5, 6, 4, 1)
    tooth = _box_tris(1.5, 0, 10 - height / 2, .18, .18, height)
    tris = np.concatenate([wall, tooth])
    _, _, report = pipe.generate_deterministic_supports(tris, 0, tier="Thin")
    audit = report["island_audit"]
    assert audit["filtered_texture_bumps"]["raster"] == filtered
    assert audit["total_islands"] + filtered == 2
    assert TriangleSoupEngine(tris).is_texture_bump(np.array([1.5, 0, 10-height]), .03) == bool(filtered)


def test_short_bridge_checks_midshaft_and_lower_normal(monkeypatch):
    engine = TriangleSoupEngine(_box_tris(0, 0, 5, 5, 5, 2))
    point = np.array([0., 0., 6.7])
    normal = np.array([0., 0., -1.])
    assert pipe._route_mini_support_bridge(engine, point, normal, .11)
    monkeypatch.setattr(engine, "segment_is_clear", lambda *a, **kw: False)
    assert pipe._route_mini_support_bridge(engine, point, normal, .11) is None
    monkeypatch.setattr(engine, "segment_is_clear", lambda *a, **kw: True)
    engine.tri_normals *= -1
    assert pipe._route_mini_support_bridge(engine, point, normal, .11) is None


def test_nudge_rejects_different_birth_or_late_layer():
    stack = dict(origin_xy=np.zeros(2), pixel_mm=.1, zs=[5.1],
                 layer_labels=[np.array([[1, 2]])])
    origin = np.array([.01, .01, 5.])
    for delta, valid in [([.01, 0, .02], True), ([.1, 0, 0], False), ([0, 0, .08], False)]:
        assert pipe._birth_match(stack, (0, 1), origin, origin + delta, .03) == valid
