"""DEC-004 geometric and load regressions. All dimensions are millimetres."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mini_support.formats.chitubox_writer import NewSupportSpec, read_model_triangles
from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import pipeline as p, self_carrying as sc
from mini_support.generator.birth_ring import blade_seam
from mini_support.generator.config import build_v061_config, build_v070_config
from mini_support.generator.mesh_ops import TriangleSoupEngine, max_cap_penetration_mm, cone_clear
from mini_support.generator.structure import arm_valid, standoff_bend_angle_deg
from mini_support.generator.surface_classifier import SurfaceMap, classify_surfaces
from test_generator import _box_tris as box
from test_generator_v061 import bump
from test_generator_v062 import blade, Clear

B = build_v070_config()
DOWN = np.array([0., 0., -1.])


def pin(x=0., role="stability", diameter=.18):
    return p.SupportCandidate(np.array([x, 0., 5.]), DOWN, role, tip_diam=diameter,
                              knee_xyz=(x, 0., 3.1))


def section(area, x=0., parents=()):
    return SimpleNamespace(area_mm2=area, centroid_xy=(x, 0.), parent_keys=parents)


def test_version_isolation():
    assert build_v061_config(mode="B").visible_max_tip_diam == .22
    assert B.enable_global_redundancy_pruning and not build_v070_config(variant="A").enable_global_redundancy_pruning
    assert (B.body_tip_diam, B.island_min_tip_diam, B.visible_max_tip_diam) == (.18,)*3
    assert B.tip_target_length_mm == 1.9 and B.tip_upper_diam_mm == .56
    with pytest.raises(ValueError):
        build_v070_config(variant="C")


@pytest.mark.parametrize("role", ["island", "overhang", "thin_edge", "birth_ring", "stability", "blade_seam"])
def test_visible_cap_has_no_secondary_leak(role):
    c = replace(pin(role=role), critical=True)
    assert p._limit_tip(c, .42, B) <= .18
    assert p._limit_tip(replace(pin(role="island"), wrist=True, critical=True), .42, B) == .28
    assert p._limit_tip(replace(pin(), rod=True), .42, B) == .24


def test_tilted_cap_and_actual_penetration():
    axis = [math.sin(math.radians(36)), 0, -math.cos(math.radians(36))]
    assert max_cap_penetration_mm(.11, .02, axis, DOWN) == pytest.approx(.084656, abs=1e-6)
    sp = NewSupportSpec((0., 0., 6.), .09, .28, .45, base_z=0., knee_xyz=(.30, 0., 4.2),
                        penetration_mm=.012)
    assert not p._path_clear(Clear(), sp, DOWN, B)
    assert p._path_clear(Clear(), replace(sp, penetration_mm=.009), DOWN, B)
    assert not p._path_clear(Clear(), replace(sp, knee_xyz=(0., 0., 4.2), penetration_mm=.026), DOWN, B)


@pytest.mark.parametrize("gap,safe,hard", [(.09, False, False), (.12, False, True),
                                            (.155, True, True), (.21, True, True)])
def test_real_sidewall_envelopes(gap, safe, hard):
    engine = TriangleSoupEngine(box(.28+gap+.1, 0., 4., .2, 2., 2.))
    args = (engine, [0., 0., 5.], [0., 0., 3.1], .09, .28)
    assert cone_clear(*args, .10) == hard
    assert cone_clear(*args, .14) == safe
    assert cone_clear(*args, .20) == (gap > .20)


def test_bend_gate_even_when_arm_elevation_is_disabled():
    a, b = (0., 0., 6.), (0., 0., 4.2)
    k = (1., 0., 4.2-math.tan(math.radians(5)))
    assert standoff_bend_angle_deg(a, b, k) == pytest.approx(85)
    sp = NewSupportSpec(a, .09, .28, .45, knee_xyz=k, standoff_xyz=b)
    assert not arm_valid(sp, replace(B, enable_arm_limits=False))
    assert arm_valid(replace(sp, knee_xyz=(1., 0., 3.1)), B)


def test_capacity_and_hull_not_weighted_centroid():
    assert p._required_capacity(2., B) == .08
    assert p._required_capacity(5., B) == .20
    assert p._required_capacity(100., B) == pytest.approx(.20*20**.62)
    group = [pin(-10., diameter=.42) for _ in range(3)] + [pin(10.)]
    assert p._load_check(section(6., 8.), group, B)[:2] == (False, False)
    assert p._load_check(section(6., 8.), group, build_v061_config())[1]
    assert p._load_check(section(6., 70.), group, B)[1]
    assert np.allclose(p._envelope_offset(np.array([[0,0],[2,0],[0,2]]), np.array([2,2])), [1.,1.])


def test_simultaneous_branches_share_then_release():
    a = pin()
    comps = {(0,1): section(6.), (1,1): section(3., parents=((0,1),)),
             (1,2): section(3., parents=((0,1),)), (2,1): section(3., parents=((1,1),))}
    layers = list(p._load_layers(comps, {(0,1): [a]}, B))
    assert layers[1][-1][id(a)] == layers[2][-1][id(a)] == .5
    assert layers[3][-1].get(id(a), 1.) == 1.


def test_reverse_prune_protected_coverage_and_downstream_margin():
    fixed = [pin(i, r) for i, r in enumerate(("island", "birth_ring", "blade_birth", "blade_seam", "rod", "sole"))]
    a, b, cover = pin(), pin(), pin(role="overhang")
    all_pins = fixed+[a,b,cover]
    checks = [(section(3.), all_pins, {}), (section(1.), [fixed[0], a], {})]
    assert p._prune_redundant(all_pins, checks, B, [{id(cover)}]) == {id(b)}
    assert not p._prune_redundant([a], [(section(5., 100.), fixed+[a], {})], B)


def test_inset_no_unknown_heavy_and_sole_boundary():
    assert SurfaceMap(None, None, {}).inset(0, np.zeros(3)) == 0
    tris = box(0., 0., 6., 4., 4., 2.)
    labels = classify_surfaces(tris, tris)
    assert labels.labels[0] == "SOLE"
    assert labels.inset(0, np.array([1.9, 0., 5.])) == pytest.approx(.1)
    assert labels.inset(0, np.array([0., 0., 5.])) == pytest.approx(2.)
    _, _, r = p.generate_deterministic_supports(tris, 0., config=B, raw_triangles=tris)
    assert r["engineering_audit"]["hidden_heavy_anchor_count"] > 0


def test_sheet_wedge_and_backed_ridge():
    assert TriangleSoupEngine(box(0,0,5.2,4,4,.4)).thin_edge_class([0,0,5], DOWN) == "sheet"
    assert TriangleSoupEngine(blade()).thin_edge_class(np.array([0,0,5]), DOWN) == "wedge"
    thick = TriangleSoupEngine(box(0,0,7.,4.,4.,4.))
    assert thick.thin_edge_class(np.array([0,0,5]), DOWN) == "relief"


def test_bent_ridge_arc_and_midpoint():
    pts = np.array([[0,0,0], [1.309,0,0], [1.309,1.309,0]])
    choices, gap = blade_seam(pts, pts[[0,2]])
    assert gap == pytest.approx(2.618) and choices[0][0] == 1
    assert blade_seam(pts, pts)[1] == pytest.approx(1.309)


def fine_sample():
    engine = TriangleSoupEngine(bump())
    stack = engine.analyze_layer_stack(.06, .08)
    b = stack["island_births"][-1]
    island = p.IslandRecord(1, np.array([.16, 0, 5]), DOWN, 5., .05, "mesh_minima",
                            b.layer_idx, (b.layer_idx,b.label_id), b.bbox_xy)
    return engine, stack, island


def test_fine_minimum_must_prove_local_history_and_host():
    engine, stack, island = fine_sample()
    detail, = sc.evaluate_self_carrying(engine, stack, [island], B, .03)
    assert detail["reason"] == "eligible"
    assert all(q["host_key"] == detail["host_key"] and q["min_overlap_ratio"] >= .9 for q in detail["phases"])
    assert detail["host_key"][0] < island.layer_idx
    assert not detail["skipped"]  # platform verification is still pending


@pytest.mark.parametrize("failure", ["clipped", "host_mismatch", "branch_mismatch", "overlap"])
def test_fine_one_phase_failure(monkeypatch, failure):
    engine, stack, island = fine_sample()
    real = sc._phase
    def phase(*args):
        result = real(*args)
        if args[6] and result["reason"] == "eligible":
            if failure == "branch_mismatch":
                result["birth_pixels"] = {(900, 900)}
            elif failure == "host_mismatch":
                result["host_key"] = island.comp_key
            else:
                result["reason"] = failure
        return result
    monkeypatch.setattr(sc, "_phase", phase)
    d, = sc.evaluate_self_carrying(engine, stack, [island], B, .03)
    assert d["reason"] == failure and not d["skipped"]
    if failure == "clipped":
        assert d["phases"][1]["window_mm"] == 9.


def test_v070_binary_cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl
    src = tmp_path/"test.stl"
    write_stl_triangles(src, box(0,0,5,2,2,2))
    monkeypatch.setattr(sys, "argv", ["auto", "--in", str(src), "--out-dir", str(tmp_path),
                                     "--rx", "0", "--ry", "0", "--v070-mode", "B"])
    auto_support_stl.main()
    job, = tmp_path.glob("*_v070B.chitubox")
    assert len(read_model_triangles(job)[0]) == 12
    report = json.loads(job.with_suffix(".report.json").read_text("utf8"))["support_report"]
    assert report["generator_version"] == "0.7.0"
    assert sum(report["role_counts"].values()) == sum(report["tip_diameter_hist_mm"].values()) == report["total_supports"]
    audit = report["engineering_audit"]
    for key in ("tip_clearance_lt_010_count", "tip_clearance_lt_014_count", "standoff_bend_gt_50_count",
                "visible_cap_depth_gt_025_count", "visible_diam_gt_018_non_exception_count"):
        assert audit[key] == 0


def test_bridge_uses_both_cones_and_separate_counts():
    tris = np.r_[box(0,0,6,4,4,2), box(0,0,10.,1.2,1.2,1.)]
    specs, braces, r = p.generate_deterministic_supports(
        tris, 0., config=replace(B, enable_surface_classification=False))
    audit = r["engineering_audit"]
    bridge, = [b for b in braces if b.kind == "mini_bridge"]
    assert audit["mini_bridge_count"] == 1 and r["island_audit"]["anchored_mini_bridge"] == 1
    assert audit["unverified_mini_bridge_count"] == 0
    assert sum(r["role_counts"].values()) == sum(r["tip_diameter_hist_mm"].values()) == len(specs)
    assert audit["contact_count_including_bridges"] == len(specs)+1
    assert bridge.radius == bridge.radius2 == .09
    for cone in p._bridge_cones(bridge):
        assert cone_clear(TriangleSoupEngine(tris), *cone, B.tip_safe_clearance_mm)


@pytest.mark.parametrize("surface", ["SOLE", "HIDDEN", "MATING"])
def test_heavy_site_requires_measured_thickness_and_inset(surface):
    c = replace(pin(), surface=surface, eff_thick=1.5, inset=.30)
    assert p.heavy_site(c)
    for invalid in (dict(inset=np.inf), dict(inset=.29), dict(eff_thick=None),
                    dict(eff_thick=1.49), dict(surface="VISIBLE"), dict(rod=True)):
        assert not p.heavy_site(replace(c, **invalid))


def test_blocked_platform_does_not_authorize_self_carry(monkeypatch):
    real = p._route_one_elbow
    def no_host(engine, stack, point, *args, **kwargs):
        if point[0] < 0:
            return None, "blocked_skipped", None
        return real(engine, stack, point, *args, **kwargs)
    monkeypatch.setattr(p, "_route_one_elbow", no_host)
    _, _, report = p.generate_deterministic_supports(
        bump(), 0., config=replace(B, enable_surface_classification=False))
    d, = report["island_audit"]["self_carrying_details"]
    assert d["reason"] == "unverified_host" and not d["skipped"]


def test_axe_keeps_both_early_wings():
    specs, _, r = p.generate_deterministic_supports(
        blade(), 0., config=replace(B, enable_surface_classification=False))
    wing, = r["engineering_audit"]["blade_births"]
    assert wing["covered"] and wing["mode"] == "V"
    assert {a["side"] for a in wing["aux"]} == {-1, 1}
    assert all(a["actual_dz"] <= .40 and specs[a["support_id"]].tip_radius == .09 for a in wing["aux"])


def test_long_wall_receives_midspan_restraint():
    from test_generator_v062 import column
    specs = [column(x, height=44) for x in (0, 3)]
    cfg = replace(B, brace_max_bays_per_wall=1)
    _, audit = p._generate_truss_braces(specs, Clear(), {"zs": []}, 0., cfg)
    assert audit["free_span_rescue_count"] > 0
    assert audit["max_effective_free_height_mm"] < 25
    assert not audit["xy_edge_crossings"] and not audit["pillar_interferences"]
