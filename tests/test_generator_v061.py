"""DEC-002 regression suite. All dimensions in mm, synthetic triangle soups only."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import pipeline as pipe, self_carrying as sc
from mini_support.generator.birth_ring import BIRTH_LAYERS, edge_windows
from mini_support.generator.config import STANDARD_CONFIG, THIN_CONFIG, build_v061_config
from mini_support.generator.mesh_ops import TriangleSoupEngine
from test_generator import _box_tris as box


A = build_v061_config()
B = build_v061_config(mode="B")
DOWN = np.array([0., 0., -1.])


def generate(tris, cfg=B, **kwargs):
    specs, _, report = pipe.generate_deterministic_supports(tris, 0, config=cfg, **kwargs)
    json.dumps(report)
    audit = report["island_audit"]
    assert audit["total_islands"] == sum(audit[k] for k in (
        "anchored_to_plate", "anchored_mini_bridge", "anchored_by_neighbor_same_comp",
        "unanchored_count", "self_carrying_skipped"))
    return specs, report


def bump(height=.12, bottom=4., width=.14):
    # A thin independent foot beside the host joins it via the cap at 5 + height.
    return np.r_[box(-1.5, 0, (bottom+6)/2, 3, 4, 6-bottom),
                 box(.135 + width/2, 0, 5+height/2, width, .32, height),
                 box(.14, 0, 5.5+height/2, .28, .38, 1-height)]


def test_presets_and_explicit_depth():
    assert THIN_CONFIG.visible_body_depth == THIN_CONFIG.visible_edge_depth == .020
    assert STANDARD_CONFIG.visible_body_depth == .025
    assert build_v061_config("Standard", "A").visible_body_depth == .020
    assert build_v061_config("Standard", "B").body_tip_diam == .26
    assert A.visible_straight_upper_diam_mm is None and not A.enable_self_carrying_filter
    assert A.enable_self_carrying_shadow and B.enable_self_carrying_shadow
    assert B.visible_straight_upper_diam_mm == .70 and B.enable_self_carrying_filter
    assert B.body_tip_diam == .20 and B.visible_edge_depth == .018
    with pytest.raises(ValueError):
        build_v061_config(mode="C")
    c = pipe.SupportCandidate(np.zeros(3), DOWN, "overhang", tip_diam=.20)
    assert pipe._depth(c, B) == .020
    assert pipe._depth(replace(c, role="thin_edge"), B) == .018
    assert list(pipe._retry_depths(replace(c, role="island", penetration_mm=.04),
                                   replace(B, visible_depth_override=.04))) == [.04]


def test_shadow_then_skip_and_no_overhang_reinsertion():
    original, a = generate(bump(), A)
    reduced, b = generate(bump())
    assert len(original) == len(reduced) + 1
    assert all(sp.contact_xyz[0] < 0 for sp in reduced)
    for report, count in ((a, 0), (b, 1)):
        audit = report["island_audit"]
        assert audit["passed"] and audit["self_carrying_candidates"] == 1
        assert audit["self_carrying_skipped"] == count
        detail, = audit["self_carrying_details"]
        assert detail["host_verified"] and detail["skipped"] == bool(count)
        assert [p["phase"] for p in detail["phases"]] == [0, .5]
        for p in detail["phases"]:
            assert p["independent_layers"] == 4 and p["merge_dz"] == .12
            assert p["min_overlap_ratio"] == 1.
            assert .25 <= p["overhang_xy"] <= .30
            assert p["host_area"] >= 4


@pytest.mark.parametrize("change,reason", [
    (dict(self_carrying_max_layers=3), "late_merge"),
    (dict(self_carrying_max_dz_mm=.11), "late_merge"),
    (dict(self_carrying_max_area_mm2=.05), "area"),
    (dict(self_carrying_min_host_area_mm2=15), "small_host"),
    (dict(self_carrying_min_host_ratio=300), "small_host"),
    (dict(self_carrying_max_overhang_xy_mm=.24), "overhang"),
])
def test_physical_guards(change, reason):
    _, report = generate(bump(), replace(B, **change))
    audit = report["island_audit"]
    assert audit["self_carrying_skipped"] == 0
    assert audit["self_carrying_details"][0]["reason"] == reason


def test_young_host_and_window_expansion():
    _, r = generate(bump(bottom=4.94))
    assert r["island_audit"]["self_carrying_details"][0]["reason"] == "host_age_or_ambiguity"
    _, r = generate(bump(), replace(B, self_carrying_min_host_area_mm2=8))
    d, = r["island_audit"]["self_carrying_details"]
    assert d["skipped"] and all(p["window_mm"] == 6 for p in d["phases"])


def test_phase_disagreement_and_real_layer_height():
    _, r = generate(bump(height=.13), replace(B, self_carrying_max_layers=4))
    d, = r["island_audit"]["self_carrying_details"]
    assert [p["reason"] for p in d["phases"]] == ["late_merge", "eligible"]
    assert not d["skipped"]
    _, r = generate(bump(), print_layer_mm=.02)
    d, = r["island_audit"]["self_carrying_details"]
    assert all(p["independent_layers"] == 6 for p in d["phases"])


def test_prefilter_and_mesh_minima_never_fine_sliced(monkeypatch):
    monkeypatch.setattr(sc, "_phase", lambda *a: pytest.fail("unexpected fine slice"))
    for tris, cfg in [(bump(height=.45), B), (bump(), replace(A, enable_self_carrying_shadow=False)),
                      (bump(width=1.1), B)]:
        _, r = generate(tris, cfg)
        assert not r["island_audit"]["self_carrying_details"]
    # Force the same eligible key through the mesh_minima path.
    eng = TriangleSoupEngine(bump())
    stack = eng.analyze_layer_stack(.06, .08)
    birth = stack["island_births"][-1]
    isl = pipe.IslandRecord(1, np.array([.16, 0, 5]), DOWN, 5., .05, "mesh_minima",
                            birth.layer_idx, (birth.layer_idx, birth.label_id), birth.bbox_xy)
    assert not sc.evaluate_self_carrying(eng, stack, [isl], B, .03)


def test_unverified_host_restores_support(monkeypatch):
    real = pipe._route_one_elbow
    def reject_host(engine, stack, point, *args, **kwargs):
        if point[0] < 0:
            return None, "blocked_skipped", None
        return real(engine, stack, point, *args, **kwargs)
    monkeypatch.setattr(pipe, "_route_one_elbow", reject_host)
    specs, r = generate(bump())
    detail, = r["island_audit"]["self_carrying_details"]
    assert detail["reason"] == "unverified_host" and not detail["skipped"]
    assert any(s.contact_xyz[0] > 0 for s in specs)


@pytest.mark.parametrize("positions,area,expected", [
    ([0, .5], .13, 1), ([0, .41, .82], .04, 1), ([0, .4], .125, 0),
    ([0, .51], .15, 0),
])
def test_cluster_guards(positions, area, expected):
    details = [dict(xyz=[x, 0, 5], host_root=(0, 1), max_pre_merge_area=area,
                    island_id=i, reason="eligible") for i, x in enumerate(positions)]
    sc._guard_clusters(details)
    assert sum(d["reason"] == "cluster_anchor" for d in details) == expected


def test_contact_skin_excludes_back_and_separate_shell():
    pt = np.array([0., 0., 5.])
    def clear(t):
        return TriangleSoupEngine(t).envelope_clear(pt-.045*DOWN, pt+.20*DOWN, .11, .15,
                                                    contact=(pt, DOWN))
    wall = box(0, 0, 6, 20, 20, 2)
    assert clear(wall)
    assert not clear(box(0, 0, 5.015, 20, 20, .03))
    assert not clear(np.r_[wall, box(.07, 0, 5.52, .05, .05, 1.)])
    assert clear(box(.48, .48, 5.5, 1, 1, 1))


def test_cluster_span_around_corner_and_separate_hosts():
    def cluster():
        return [dict(xyz=[x, y, 5], host_root=(0, 1), max_pre_merge_area=.03,
                     island_id=i, reason="eligible")
                for i, (x, y) in enumerate([(0, 0), (.45, 0), (.45, .45)])]
    group = cluster()
    sc._guard_clusters(group)
    assert group[0]["reason"] == "cluster_anchor"
    for change in (dict(host_root=(0, 2)), dict(xyz=[.45, 0, 5.1])):
        group = cluster()
        group[1].update(change)
        sc._guard_clusters(group)
        assert all(d["reason"] == "eligible" for d in group)


def test_cluster_keeps_one_real_light_anchor():
    teeth = [box(.205, y, 5.06, .14, .24, .12) for y in (-.45, 0., .45)]
    tris = np.concatenate([box(-1.5, 0, 5, 3, 4, 2), box(.14, 0, 5.56, .28, 1.4, .88), *teeth])
    specs, report = generate(tris)
    audit = report["island_audit"]
    assert audit["passed"] and audit["self_carrying_skipped"] == 2
    anchor, = [s for s in specs if s.contact_xyz[0] > 0]
    assert anchor.tip_radius <= .11
    assert len({d["representative"] for d in audit["self_carrying_details"]}) == 1


def test_interlayer_overlap_never_dilated():
    old = np.zeros((5, 5), bool)
    old[2, 2] = True
    labels = np.zeros_like(old, dtype=int)
    labels[2, 3] = 1
    assert sc._single_label(labels, old) == 0
    labels[2, 2] = 1
    assert sc._single_label(labels, old) == 1


def test_retry_order_and_upgrade_depth_lock(monkeypatch):
    real = pipe._route_one_elbow
    calls = []
    def shallow_only(*args, penetration, **kwargs):
        calls.append(penetration)
        if penetration > .02:
            return None, "blocked_skipped", None
        return real(*args, penetration=penetration, **kwargs)
    monkeypatch.setattr(pipe, "_route_one_elbow", shallow_only)
    monkeypatch.setattr(pipe, "_route_mini_support_bridge", lambda *a: pytest.fail("late bridge"))
    cfg = replace(B, enable_surface_classification=False, visible_body_depth=.045)
    specs, r = generate(box(0, 0, 10, 4, 4, 3), cfg)
    assert calls[:3] == [.045, .030, .020]
    assert specs[0].tip_radius == .14 and specs[0].penetration_mm == .020
    assert r["engineering_audit"]["shallow_birth_rescues"][0]["rescue_depth_limit"] == .020


def test_retry_failure_strict_override_and_bridge_order(monkeypatch):
    calls = []
    def blocked(*args, penetration, **kwargs):
        calls.append(penetration)
        return None, "blocked_skipped", None
    monkeypatch.setattr(pipe, "_route_one_elbow", blocked)
    monkeypatch.setattr(pipe, "_route_mini_support_bridge", lambda *a: calls.append("bridge"))
    cfg = replace(A, enable_surface_classification=False, visible_body_depth=.04)
    for override, first in ((None, [.04,.03,.02]), (.04, [.04])):
        calls.clear()
        generate(box(0, 0, 8, .8, .8, .8), cfg, visible_depth_override=override)
        assert calls[:len(first)] == first and calls.index("bridge") >= len(first)
        if override:
            assert set(calls) == {.04, "bridge"}


def test_visible_all_paths_and_critical_exception():
    specs, report = generate(box(0, 0, 10, 5, 5, 3), replace(B, enable_surface_classification=False))
    audit = report["engineering_audit"]
    assert audit["visible_secondary_or_heavy_count"] == 0
    assert all(report["role_counts"][role] for role in ("birth_ring", "stability", "overhang"))
    exception, = audit["visible_exceptions"]
    assert exception["reason"] == "critical_island" and exception["island_id"] == 0
    assert specs[0].tip_radius == .14
    assert all(s.tip_radius <= .11 for s in specs[1:])
    assert all(s.tip_upper_radius == .35 for s in specs[1:] if s.standoff_xyz is None)
    assert audit["min_visible_root_gap_mm"] >= .28
    window, = audit["birth_windows"]
    assert window["min_any_anchor_dz"] == window["min_plate_anchor_dz"] == 0
    assert window["first_anchor_kind"] == "plate"


def test_rod_exceptions():
    specs, r = generate(box(0, 0, 12, 1, 1, 8))
    exceptions = r["engineering_audit"]["visible_exceptions"]
    assert len(exceptions) == len(specs) == 3
    assert all(x["reason"] == "rod" and x["tip_diam"] == .24 for x in exceptions)


def test_close_pair_cannot_silently_share_anchor():
    t = np.r_[box(0, 0, 6, .12, .12, .5), box(.24, 0, 6, .12, .12, .5)]
    specs, report = generate(t, replace(A, enable_surface_classification=False))
    assert len(specs) == 1
    audit = report["island_audit"]
    assert audit["unanchored_count"] == 1
    assert audit["unanchored_islands"][0]["reject_clearance"] > 0


def test_birth_layers_respect_print_pitch():
    eng = TriangleSoupEngine(box(0, 0, 6, 2, 2, 2))
    pt = np.array([0., 0., 5.])
    windows = list(edge_windows(eng, pt, .05, layers=BIRTH_LAYERS))
    assert [i for i, _, _ in windows] == [1, 2, 3, 4]
    assert all(abs(pos[2]-5) < 1e-6 for _, _, options in windows for pos, _ in options)
    assert np.array_equal(pt, [0., 0., 5.])


def test_early_rescue_preserves_origin_and_plate_time(monkeypatch):
    origins = []
    def windows(engine, point, print_layer_mm, *, layers=None):
        origins.append(point.copy())
        assert print_layer_mm == .025
        if layers == BIRTH_LAYERS:
            yield 3, 9., [(np.array([0., 0., 5.075]), DOWN)]
    def route(engine, stack, pt, *args, **kwargs):
        if pt[2] > 5.05:
            return (0., 0., 3.5), "direct", None
        return None, "blocked_skipped", None
    monkeypatch.setattr(pipe, "edge_windows", windows)
    monkeypatch.setattr(pipe, "_route_one_elbow", route)
    monkeypatch.setattr(pipe, "_route_mini_support_bridge", lambda *a: pytest.fail("premature bridge"))
    _, r = generate(box(0, 0, 6, 3, 3, 2), replace(A, enable_surface_classification=False),
                    print_layer_mm=.025)
    window, = r["engineering_audit"]["birth_windows"]
    assert len(origins) == 2 and np.array_equal(*origins)
    assert window["birth_z"] == 5 and window["min_plate_anchor_dz"] == .075
    assert window["first_anchor_kind"] == "plate"


@pytest.mark.parametrize("late", [False, True])
def test_unverified_bridge_and_late_plate_are_not_critical_passes(monkeypatch, late):
    def windows(engine, point, print_layer_mm, *, layers=None):
        if layers is None and late:
            yield 6, 9., [(np.array([1., 1., 5.16]), DOWN)]
    def route(engine, stack, pt, *args, **kwargs):
        if pt[2] > 5.12:
            return (1., 1., 3.6), "direct", None
        return None, "blocked_skipped", None
    def unsupported(engine, point, normal, radius, depth):
        return pipe.BraceSpec(tuple(point), (0., 0., 2.), radius, radius, "mini_bridge")
    monkeypatch.setattr(pipe, "edge_windows", windows)
    monkeypatch.setattr(pipe, "_route_one_elbow", route)
    monkeypatch.setattr(pipe, "_route_mini_support_bridge", unsupported)
    _, r = generate(box(0, 0, 6, 3, 3, 2), replace(A, enable_surface_classification=False))
    audit = r["engineering_audit"]
    window, = audit["birth_windows"]
    assert window["min_any_anchor_dz"] == 0 and window["first_anchor_kind"] == "mini_bridge"
    assert window["min_plate_anchor_dz"] == (.16 if late else None)
    assert not window["bridge_verified"] and "critical_birth_late_plate" in audit["errors"]
    assert r["island_audit"]["anchored_mini_bridge"] == 0
    assert r["island_audit"]["unanchored_count"] == 1


def test_nonvisible_retry_ignores_visible_override_and_switch_disables_retry():
    c = pipe.SupportCandidate(np.zeros(3), DOWN, "island", surface="MATING", penetration_mm=.04)
    cfg = replace(A, visible_depth_override=.03)
    assert list(pipe._retry_depths(c, cfg)) == [.04, .03, .02]
    assert list(pipe._retry_depths(c, replace(cfg, enable_shallow_birth_retry=False))) == [.04]
    assert pipe._depth(replace(c, rescue_depth_limit=.02), cfg) == .02


@pytest.mark.parametrize("mode", ["A", "B"])
def test_both_cli_exports_and_tagged_json(mode, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl
    import generate_supports
    src = tmp_path/"bump.stl"
    write_stl_triangles(src, bump())
    monkeypatch.setattr(sys, "argv", ["auto", "--in", str(src), "--out-dir", str(tmp_path),
                                     "--rx", "0", "--ry", "0", "--v061-mode", mode])
    auto_support_stl.main()
    summary, = tmp_path.glob(f"batch*_v061{mode}_summary.json")
    job, = json.loads(summary.read_text(encoding="utf8"))
    assert job["exported"] and job["v061_mode"] == mode
    for key in ("out", "out_stl"):
        assert Path(job[key]).stem.endswith("_v061"+mode) and Path(job[key]).is_file()
    monkeypatch.setattr(sys, "argv", ["generate", "--in", job["out"], "--v061-mode", mode,
                                     "--out", str(tmp_path/"again.chitubox"),
                                     "--report-json", str(tmp_path/"result.json")])
    generate_supports.main()
    for ext in (".chitubox", ".stl"):
        assert (tmp_path/f"again_v061{mode}{ext}").stat().st_size
    report = json.loads((tmp_path/f"result_v061{mode}.json").read_text(encoding="utf8"))
    assert report["exported"] and report["report"]["v061_mode"] == mode
