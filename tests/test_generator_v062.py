"""DEC-003 geometric regression suite, using only synthetic meshes."""
from dataclasses import replace
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from mini_support.formats.chitubox import read_records
from mini_support.formats.chitubox_writer import NewSupportSpec, write_chitubox_from_triangles
from mini_support.generator import pipeline as p
from mini_support.generator.birth_ring import blade_windows, _blade_samples
from mini_support.generator.config import build_v061_config
from mini_support.generator.structure import arm_geometry, arm_valid, arm_audit, members, SupportIndex
from test_generator import _box_tris as box


A = build_v061_config()
B = build_v061_config(mode="B")


def blade(drift=0., offset=0.):
    points = np.array([(offset + drift*z + x*(.08 + 1.2*z), y*(.09 + .28*z), 5+z)
                       for z in (0., 1.3) for x in (-1, 1) for y in (-1, 1)])
    hull = ConvexHull(points)
    tris = points[hull.simplices]
    for tri, eq in zip(tris, hull.equations):
        if np.cross(tri[1]-tri[0], tri[2]-tri[0]) @ eq[:3] < 0:
            tri[[1, 2]] = tri[[2, 1]]
    return tris


def generate(tris, cfg=A, **kw):
    specs, _, r = p.generate_deterministic_supports(
        tris, 0., config=replace(cfg, enable_surface_classification=False), **kw)
    json.dumps(r)
    return specs, r["engineering_audit"]


class Clear:
    def envelope_clear(self, *args, **kwargs):
        return True


def column(x, y=0., height=20.):
    return NewSupportSpec((x, y, height+2.6), .11, .41, .43,
                          base_z=0., knee_xyz=(x, y, height+1.), penetration_mm=.02)


def truss(specs, engine=None, **settings):
    return p._generate_truss_braces(specs, engine or Clear(), {"zs": []}, 0., replace(A, **settings))


def elbow(x, dz):
    return replace(column(0), contact_xyz=(0., 0., 20.), knee_xyz=(x, 0., 20.-dz))


def test_coaxial_14_58_rejected():
    sp = elbow(14., 5.8)
    r = {}
    assert not arm_valid(sp, A, r)
    assert r == {"reject_arm_xy": 1, "reject_arm_angle": 1}
    assert arm_geometry(sp, A)["length"] == pytest.approx(13.68, abs=.02)


@pytest.mark.parametrize("mode", ["single", "selective_dogleg"])
def test_high_dot_cannot_bypass_arm_limit(monkeypatch, mode):
    pt = np.array([0., 0., 20.])
    normal = np.array([4.5, 0., -1.6])
    normal /= np.linalg.norm(normal)
    monkeypatch.setattr(p, "_column_clear_in_volume",
                        lambda x, y, z, *a, **kw: abs(x-4.5) < .01 and abs(z-18.4) < .01)
    rejects = {}
    result = p._route_one_elbow(Clear(), {"zs": []}, pt, normal, 0., 1.6, .43, np.zeros(2),
                                tip_mode=mode, wide_search=True, rejects=rejects, cfg=A)
    assert result[0] is None and rejects["reject_arm_angle"]


def test_single_autosplit_arm_limit():
    sp = elbow(4., 2.)
    assert sp.standoff_xyz is None and arm_geometry(sp, A)["low"]
    assert not arm_valid(sp, A)


def test_short_arm_30deg_exception():
    for angle, expected in [(29., False), (30.1, True), (33., True)]:
        theta = math.radians(angle)
        assert arm_valid(elbow(2.9*math.cos(theta), 2.9*math.sin(theta)), A) == expected
    assert not arm_valid(elbow(3., 2.), A)


def test_long_steep_arm_preserved():
    sp = elbow(5.414, 7.54)
    a = arm_geometry(sp, A)
    assert arm_valid(sp, A) and a["length"] == pytest.approx(7.814, abs=.01)
    assert a["angle"] == pytest.approx(54.33, abs=.1)


def test_upgrade_rechecks_arm_geometry(monkeypatch):
    seen = []
    def veto(sp, cfg, rejects):
        if sp.tip_radius >= .14:
            seen.append(sp)
            return False
        return arm_valid(sp, cfg, rejects)
    monkeypatch.setattr(p, "arm_valid", veto)
    monkeypatch.setattr(p, "_limit_tip", lambda c, d, cfg: d if d == .28 else min(d, .22))
    specs, audit = generate(box(0, 0, 8, 5, 5, 4), replace(A, area_capacity_k=.5))
    assert seen and audit["upgrade_rollbacks"] > 0
    assert all(sp.tip_radius < .14 for sp in specs)


def test_exported_arm_matches_audit(tmp_path):
    sp = elbow(5.414, 7.54)
    job = tmp_path / "arm.chitubox"
    write_chitubox_from_triangles(job, box(0, 0, 21, 1, 1, 2), "tip", [sp])
    _, records = read_records(job)
    r = records[1]
    assert r.sub == 3
    audit = arm_audit([sp], [p.SupportCandidate(None, None, "island")], [1.], A)
    xy = math.hypot(r.x-r.x2, r.y-r.y2)
    assert audit["arm_max_xy_mm"] == pytest.approx(xy, abs=1e-6)
    assert audit["arm_min_angle_deg"] == pytest.approx(math.degrees(math.atan2(r.top_z-r.bot_z, xy)))


def test_soft_pillar_gap_and_only_anchor_fallback(monkeypatch):
    idx = SupportIndex()
    idx.put(0, members(column(0, height=4)))
    def route():
        return p._route_one_elbow(Clear(), {"zs": []}, np.array([0., 0., 10.]),
                                  np.array([0., 0., -1.]), 0., 1.6, .43, np.zeros(2), index=idx)
    assert math.hypot(*route()[0][:2]) >= 1.01
    monkeypatch.setattr(p, "_column_clear_in_volume", lambda x, y, *a, **kw: x == y == 0)
    assert route()[0][:2] == (0., 0.)


def test_empty_wall_releases_degree():
    class BlockRight:
        def envelope_clear(self, a, b, *args, **kwargs):
            return max(a[0], b[0]) <= 0.
    rods, a = truss([column(0), column(2), column(-3)], BlockRight(), brace_max_neighbors=1,
                    enable_orphan_pillar_rescue=False)
    assert a["brace_reject_histogram"]["empty_wall"] and a["empty_topology_edges"] == 0
    assert rods and all({r.p1[0], r.p2[0]} == {-3., 0.} for r in rods)


def test_short_intermediate_pillar_below_brace():
    rods, a = truss([column(0), column(5), column(2.5, height=3)])
    assert rods and all(min(r.p1[2], r.p2[2]) > 4 for r in rods)
    assert a["pillar_interferences"] == 0


def test_overlapping_pillar_cluster():
    _, a = truss([column(0), column(.3), column(.6)])
    assert a["structural_cluster_count"] == a["unbraced_cluster_count"] == 1
    assert a["overlapping_pillar_pairs"] == 3


@pytest.mark.parametrize("x,h", [(1.2, 20), (.2, 1.), (.83, 20)])
def test_raft_overlap_not_structural_cluster(x, h):
    _, a = truss([column(0), column(x, height=h)])
    assert a["structural_cluster_count"] == 0


def test_cluster_external_brace():
    rods, a = truss([column(0), column(.35), column(4)])
    assert rods and all({r.p1[0], r.p2[0]} == {.35, 4.} for r in rods)
    assert a["unbraced_cluster_count"] == 0 and a["pillar_interferences"] == 0
    assert max(a["effective_free_height_mm"]) < 15


def test_rescue_no_unintended_crossing():
    specs = [column(0), column(7), column(3.5, -3.5), column(3.5, 3.5)]
    rods, a = truss(specs, brace_max_xy_mm=3., brace_rescue_min_xy_mm=6.)
    assert a["orphan_rescue_succeeded"] == 1 and a["orphan_rescue_failed"] == 2
    assert a["xy_edge_crossings"] == a["pillar_interferences"] == 0
    assert rods and all(r.p2[2]-r.p1[2] >= math.dist(r.p2[:2], r.p1[:2]) for r in rods)


def test_orphan_not_starved_by_short_edges():
    rods, _ = truss([column(0, height=33), column(5), column(7)], brace_max_neighbors=1,
                    enable_orphan_pillar_rescue=False)
    assert rods and all(0 in (r.p1[0], r.p2[0]) for r in rods)


def test_budget_prioritizes_real_orphans():
    rods, a = truss([column(0, height=33), column(5), column(7)], brace_target_max_per_pillar=.3)
    assert len(rods) == 1 and a["brace_budget_truncated"]
    assert 0 in (rods[0].p1[0], rods[0].p2[0])


@pytest.mark.parametrize("height,diam", [(15, .95), (25, 1.05), (40, 1.15), (55, 1.15), (56, 1.25)])
def test_thickening_preserves_tip(height, diam):
    specs = [column(0, height=height)]
    before = specs[0]
    _, a = truss(specs)
    assert specs[0] == replace(before, pillar_radius=diam/2, base_top_radius=diam/2)
    assert a["pillar_thickened_count"] == 1


def test_pillar_thickening_rollback(monkeypatch):
    specs = [column(0)]
    monkeypatch.setattr(p, "_path_clear", lambda *args: False)
    _, a = truss(specs)
    assert a["pillar_thicken_rollbacks"] == 1 and specs == [column(0)]


def test_neighbour_prevents_thickening():
    specs = [column(0), column(.92)]
    _, a = truss(specs)
    assert a["pillar_thicken_rollbacks"] == 2


def test_high_free_span_despite_low_brace():
    rods, a = truss([column(0, height=50), column(3, height=12)])
    assert rods and a["effective_free_height_mm"][0] >= 38
    assert a["high_risk_pillars"] == [0]
    _, audit = generate(box(0, 0, 48, .8, .8, 1))
    assert "unsupported_free_span" in audit["errors"]


@pytest.mark.parametrize("cfg,depth", [(A, .020), (B, .018)])
def test_v_blade_birth_two_sides(cfg, depth):
    specs, e = generate(blade(), cfg)
    window, = e["blade_births"]
    assert window["mode"] == "V" and window["early"] == 2
    assert e["blade_bilateral_coverage"] and e["birth_ring_count"] == 0
    assert {a["side"] for a in window["aux"]} == {-1, 1}
    assert all(specs[a["support_id"]].penetration_mm == depth for a in window["aux"])
    assert e["blade_cross_merge_count"] == 0


def test_asymmetric_blade_birth():
    _, e = generate(blade(1.6))
    w, = e["blade_births"]
    assert w["mode"] == "eccentric" and w["early"] == 1
    assert w["aux"][0]["projection"] > .35


def test_adaptive_margin_thin_wings():
    mask = np.zeros((61, 81), bool)
    mask[10:51, 30:51] = True
    mask[28:33, 5:76] = True
    pts = np.array(list(_blade_samples(mask, np.zeros(2), np.array([1., 0.]),
                                       .05, np.zeros(2), .12)))
    assert pts[:, 0].min() < .5 and pts[:, 0].max() > 3.5


def test_hit_dz_not_window_dz(monkeypatch):
    original = p.blade_windows
    def late_windows(*args):
        for w in original(*args):
            if w["dz"] < .75:
                w["options"] = []
            yield w
    monkeypatch.setattr(p, "blade_windows", late_windows)
    _, e = generate(blade())
    w, = e["blade_births"]
    assert w["early"] == 2
    for a in w["aux"]:
        assert a["actual_dz"] == pytest.approx(a["xyz"][2]-w["birth_origin"][2])
        assert a["actual_dz"] <= .60


def test_fast_merge_rivet_no_blade_support():
    from test_generator_v061 import bump
    for cfg in (A, B):
        _, e = generate(bump(), cfg)
        assert e["blade_birth_count"] == e["blade_aux_count"] == 0


def test_backed_relief_rejects_blade_aux(monkeypatch):
    monkeypatch.setattr(p.TriangleSoupEngine, "backed_relief", lambda self, pt, n: pt[2] > 5.1)
    _, e = generate(blade())
    assert e["blade_birth_count"] == 1 and e["blade_aux_count"] == 0
    assert "blade_coverage" in e["warnings"]


@pytest.mark.parametrize("merge", [False, True])
def test_no_cross_component_transfer(merge):
    class Slices:
        bbox_min, bbox_max = np.zeros(3), np.ones(3)
        def _segment_candidates(self, *args):
            return np.array([3, 3])
        def rasterize_slice(self, z, origin, px, nx, ny, *, face_ids):
            assert face_ids.tolist() == [3]
            mask = np.zeros((ny, nx), bool)
            mid = ny//2
            if z < .15 or merge:
                mask[mid, mid] = True
            start = mid+1 if z >= .15 else mid+2
            mask[mid, start:mid+10] = True
            return mask
    assert not list(blade_windows(Slices(), np.zeros(3), .03, A))


def test_blade_aux_root_clearance():
    _, e = generate(blade())
    assert e["blade_min_root_gap_mm"] >= .28
    w, = e["blade_births"]
    assert min(math.dist(a["xyz"], w["birth_origin"]) for a in w["aux"]) >= .60
    _, e = generate(blade(), replace(A, visible_min_root_clearance_mm=2.))
    assert e["blade_aux_count"] == 0


def test_blade_aux_not_upgraded():
    cfg = replace(A, area_capacity_k=3., blade_aux_tip_diam=.32)
    specs, e = generate(blade(), cfg)
    assert e["blade_aux_count"] == 2
    assert all(specs[a["support_id"]].tip_radius == .10 for a in e["blade_births"][0]["aux"])
    c = p.SupportCandidate(None, None, "blade_birth", surface="HIDDEN")
    assert p._limit_tip(c, .36, A) == .18


def test_blade_budget_no_explosion():
    cfg = replace(A, blade_max_auto_births=1, blade_max_total_aux=1)
    _, e = generate(np.r_[blade(), blade(offset=8.)], cfg)
    assert e["blade_birth_count"] == e["blade_aux_count"] == 1
    assert "blade_budget" in e["warnings"] and e["blade_deferred_islands"]


@pytest.mark.parametrize("pitch", [.02, .03, .05])
def test_blade_layer_pitch_invariance(pitch):
    for drift, n in [(0, 2), (1.6, 1)]:
        _, e = generate(blade(drift), print_layer_mm=pitch)
        assert e["blade_births"][0]["early"] == n


def test_protected_regions_and_independent_switches():
    _, e = generate(blade(), replace(A, protected_regions=((.2, -2, 5, 3, 2, 6),)))
    assert e["protected_roi_new_contacts"] == 0
    assert e["blade_aux_count"] == 1
    _, e = generate(blade(), replace(B, enable_blade_birth_guard=False))
    assert e["blade_birth_count"] == 0
    assert not A.enable_self_carrying_filter and B.enable_self_carrying_filter


def test_cli_retains_individual_reports_and_blocks_failures(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    from mini_support.formats.stl import write_stl_triangles
    monkeypatch.setattr(cli, "generate_deterministic_supports",
                        lambda *a, **kw: ([], [], dict(island_audit=dict(passed=True),
                                                      engineering_audit=dict(status="FAIL", errors=["arm_geometry"]))))
    for name in ("a", "b"):
        src = tmp_path / (name+".stl")
        write_stl_triangles(src, blade())
        result = cli.process_one_stl(src, src.with_suffix(".chitubox"), rx_deg=0., ry_deg=0.)
        assert not result["exported"]
    assert len(list(tmp_path.glob("*.report.json"))) == 2


def test_visible_clearance_is_export_failure(monkeypatch):
    # Mimic an old import that bypassed the routing check by changing only the
    # final audit measurement.
    original = p._root_gap
    def too_close(point, diameter, other):
        if point[0] < other.point[0]:
            return .279
        return original(point, diameter, other)
    monkeypatch.setattr(p, "_root_gap", too_close)
    _, e = generate(np.r_[box(-3, 0, 5, .6, .6, 1), box(3, 0, 6, .6, .6, 1)])
    assert e["status"] == "FAIL" and "visible_root_clearance" in e["errors"]


def test_same_count_different_births_are_not_a_pass():
    reference = [dict(island_id=i, source="raster", comp_key=(1, i+1),
                      birth_origin=[float(i), 0., 1.], mode=mode)
                 for i, mode in enumerate(("plate", "unanchored", "plate"))]
    current = [dict(r, mode=mode) for r, mode in zip(reference, ("unanchored", "plate", "mini_bridge"))]
    result = p._island_changes(current, {"anchors": reference})
    assert result["new_unanchored_islands"] == [0] and result["recovered_islands"] == [1]
    assert len(result["anchor_mode_changes"]) == 3
    current[0]["comp_key"] = (1, 42)
    with pytest.raises(ValueError):
        p._island_changes(current, {"anchors": reference})


def test_no_contact_crossing_and_high_brace_above_low_pillar():
    from mini_support.generator.structure import Member
    a = Member((0., 0., 1.), (4., 0., 5.), .2)
    assert a.hits(Member((2., -3., 3.), (2., 3., 3.), .1))
    assert not a.hits(Member((2., -3., 5.), (2., 3., 5.), .1))
    assert not a.hits(Member((3., 0., 0.), (3., 0., 2.), .4))


def test_no_unresolved_weld_exemption():
    # A fused third pillar directly ahead is still an obstruction.
    from mini_support.generator.structure import Member, third_pillar, pillar_clusters
    parts = [members(column(x)) for x in (0, 5, .5)]
    graph = pillar_clusters(parts, A)[2]
    rod = Member((0, 0, 3), (5, 0, 10), .28)
    assert third_pillar(rod, 0, 1, parts, graph, [2], .08)


def test_disabled_rescue_and_thickening():
    specs = [column(0), column(7)]
    rods, a = truss(specs, enable_orphan_pillar_rescue=False, enable_tall_pillar_thickening=False)
    assert not rods and not a["orphan_rescue_attempted"]
    assert not a["pillar_thickened_count"]
