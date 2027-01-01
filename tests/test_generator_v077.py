"""DEC-002 C1. Synthetic birth planes, bevel witnesses and writer geometry."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import bridge_planner as bp, contact_proof as proof, pipeline as p
from mini_support.generator.config import (
    V076Config, V077Config, build_v072_config, build_v073_config, build_v074_config,
    build_v075_config, build_v076_config, build_v077_config,
)
from test_generator import _box_tris as box
from test_generator_v074 import generate


CFG = build_v077_config()
DOWN = np.array([0., 0., -1.])


def test_presets_and_frozen_hashes():
    assert Path(p.__file__).resolve().parents[3] == Path(__file__).resolve().parents[1]
    for build, digest in (
        (build_v072_config, "338a7fa7cd3796dd8d2c44ac4e221b0b6407442e106a538b038ec5e37c5c1224"),
        (build_v073_config, "5b2469909413aa9780adad07dd107bdec301b56b5407b53cdf7ca525ad87a806"),
        (build_v074_config, "64569ee444188010dacb3aa3119782578aa8667f211095a8c18169f985529900"),
        (build_v075_config, "b77fb6cb93aebe4345d5d146ce66d46004f9e7593d18cf27b0792fc0f6bd15d5"),
        (build_v076_config, "3585e7b9cc26136e57e8cd696e6ac03a098a7f389c659333a93335ede64f5fa2"),
    ):
        assert hashlib.sha256(json.dumps(asdict(build()), sort_keys=True).encode()).hexdigest() == digest
    assert isinstance(CFG, V077Config) and isinstance(CFG, V076Config)
    assert CFG.generator_version == "0.7.7"
    assert CFG.enable_positive_bevel_proof and CFG.enable_birth_plane_guided_search and CFG.enable_top_seat_cache
    assert (CFG.bevel_min_dot_n, CFG.bevel_min_projected_ratio, CFG.bevel_max_low_dot_area_ratio) == (.20, .65, .25)
    assert not CFG.experimental_short_rescue_tip
    epic = build_v077_config("Standard", on_plate=True, epic=True)
    assert epic.name == "Standard" and epic.epic and epic.on_plate
    with pytest.raises(ValueError):
        build_v077_config(mode="B")


@pytest.mark.parametrize("plate", [False, True])
def test_cli_mode(plate, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    src = tmp_path/"sample.stl"
    write_stl_triangles(src, box(0, 0, 3, 4, 4, 2))
    args = ["auto", "--in", str(src), "--out-dir", str(tmp_path), "--v077-mode", "A"]
    if plate:
        args.append("--on-plate")
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    tag = "_v077A_plate" if plate else "_v077A"
    report, = tmp_path.glob(f"*{tag}.report.json")
    summary, = tmp_path.glob(f"*{tag}_summary.json")
    assert summary.stat().st_size > 0
    row = json.loads(report.read_bytes())
    assert row["support_report"]["generator_version"] == "0.7.7"
    assert row["v077_mode"] == "A" and row["on_plate"] == plate
    for mode in ("v076", "v075", "v074", "v073", "v072", "v071", "v070", "v061"):
        flag = "B" if mode in ("v072", "v071") else "A"
        monkeypatch.setattr(sys, "argv", args+[f"--{mode}-mode", flag])
        with pytest.raises(SystemExit):
            cli.main()
        with pytest.raises(ValueError):
            cli.process_one_stl(src, tmp_path/"bad.chitubox", v077_mode="A", **{mode+"_mode": flag})


@pytest.fixture
def patch():
    t = box(0, 0, .5, 2, 2, 1)
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    s = p.classify_surfaces(t, t, engine=e, stack=e.analyze_layer_stack(.06, .08), adjacency=True, precise=True)
    return e, s


def seat(patch, dot=.20, *, offset=.03, cfg=CFG, radius=.08, birth=0., lift=5.018, **kw):
    """Control the adjacent facet normal independently of its clipped area."""
    e, s = patch
    e.tri_normals[1] = [math.sqrt(1-dot**2), 0., -dot]
    bed = p.BuildPlateContext.from_model(0., lift)
    pt = np.array([offset, -offset, 0.])
    cone = pt-.008*DOWN, pt+DOWN, radius, .12
    spec = p.NewSupportSpec(tuple(cone[0]), radius, .12, .30, knee_xyz=tuple(cone[1]),
                            base_z=bed.base_z, penetration_mm=.008)
    meta, reasons = {}, {}
    area = proof.seat_area(e, s, bed, .03, cfg, pt, DOWN, 0, cone, birth_z=birth,
                           spec=spec, measured=meta, rejects=reasons, **kw)
    return area, reasons, meta


def test_strict_first_and_bevel_limits(patch):
    strict, reasons, meta = seat(patch, .65)
    assert strict > 0 and not reasons and "positive_bevel" not in meta
    area, reasons, meta = seat(patch, radius=.09)
    row = meta["positive_bevel"]
    assert not reasons and 0 < area == row["area_mm2"] < math.pi*.09**2
    assert row["min_dot_n"] == .20 and 0 < row["low_dot_area_ratio"] <= .25
    assert row["projected_ratio"] == pytest.approx(1-.80*row["low_dot_area_ratio"])
    for cfg in (build_v076_config(), replace(CFG, enable_positive_bevel_proof=False),
                replace(CFG, bevel_min_dot_n=.21), replace(CFG, bevel_min_projected_ratio=.95),
                replace(CFG, bevel_max_low_dot_area_ratio=.10)):
        assert seat(patch, cfg=cfg)[1] == {"normal_dot": 1}
    # The larger low-dot patch passes the projected-ratio test in isolation.
    assert seat(patch, .64, offset=.01)[1] == {"normal_dot": 1}
    assert seat(patch, .64, offset=.01, cfg=replace(CFG, bevel_max_low_dot_area_ratio=.5))[0] > 0
    assert "positive_bevel" not in seat(patch, cfg=build_v077_config(epic=True))[2]


@pytest.mark.parametrize("dot", [.19999, .10, 0., -.10])
def test_hard_floor_and_diagnostic(patch, dot):
    area, reasons, meta = seat(patch, dot, cfg=replace(CFG, bevel_min_dot_n=0.))
    assert not area and not meta and reasons.pop("normal_dot") == 1
    assert reasons == ({"bevel_dot_00_02": 1} if dot >= 0 else {})


@pytest.mark.parametrize("options", [{"radius": .091}, {"birth": None}, {"strong": True}, {"relay_anchor": True}])
def test_bevel_exclusions(patch, options):
    assert seat(patch, **options) == (0., {"normal_dot": 1}, {})


def test_upward_bridge_foot_keeps_strict_normals(patch):
    e, s = patch
    pt, up = np.array([.03, -.03, 1.]), -DOWN
    bed = p.BuildPlateContext.from_model(0., 5.018)
    cone = pt-.008*up, pt+.6*up, .08, .08
    args = e, s, bed, .03, CFG, pt, up, 2, cone
    assert proof.seat_area(*args, opposite=True) > 0
    e.tri_normals[3] = [math.sqrt(.96), 0., .20]
    meta, reasons = {}, {}
    assert not proof.seat_area(*args, opposite=True, measured=meta, rejects=reasons)
    assert not meta and reasons == {"normal_dot": 1}


def test_protection_shell_chain_and_weak_fallback(patch, monkeypatch):
    e, s = patch
    labels = s.labels.copy()
    labels[1] = "PROTECTED"
    protected = SimpleNamespace(**{**vars(s), "labels": labels})
    assert seat((e, protected))[1] == {"protected_face": 1}
    shell = s.shell_id.copy()
    shell[1] += 1
    other = SimpleNamespace(**{**vars(s), "shell_id": shell})
    assert seat((e, other))[1] == {"different_shell": 1}
    with monkeypatch.context() as m:
        m.setattr(proof, "_downward_chain", lambda *_: False)
        assert seat(patch)[1] == {"downward_chain": 1}
    with monkeypatch.context() as m:
        m.setattr(proof, "_connected", lambda *_: set())
        assert seat(patch)[1] == {"disconnected_patch": 1}
    s.closed_faces[0] = False
    monkeypatch.setattr(proof, "_local_solid", lambda *_: False)
    area, _, meta = seat(patch, verify_contact=lambda *_: ("VISIBLE", 0., ""))
    assert not area and meta == {"open_patch": True}


@pytest.mark.parametrize("options,reason", [
    ({"birth": -.03}, "model_plane_empty"), ({"lift": 5.009}, "support_overlap_empty")])
def test_distinct_plane_rejects_no_weak_credit(patch, options, reason):
    assert seat(patch, **options) == (0., {reason: 1}, {})
    assert seat(patch, 1., cfg=build_v076_config(), **options)[1] == {"no_plane_overlap": 1}


def bevel_box(z):
    # Closed trapezoidal prism. The front side is 0.25 mm wider at the top.
    t = box(0, 0, z, .6, .6, 1)
    t[:, :, 1] -= .25*((t[:, :, 2] > z) & (t[:, :, 1] < 0))
    return t


def cavity(top):
    return np.r_[box(0, 0, .505, 4, 4, 1.01), top]


def test_bevel_pin_review_and_mature_credit(monkeypatch):
    real = p._route_one_elbow
    def rescue_only(*args, **kwargs):
        if not kwargs.get("rescue"):
            return None, "blocked_skipped", None
        return real(*args, **kwargs)
    monkeypatch.setattr(p, "_route_one_elbow", rescue_only)
    t = bevel_box(.5)
    cfg = replace(CFG, enable_birth_plane_guided_search=False)
    pins, _, report = p.generate_deterministic_supports(t, 1.-5.018, raw_triangles=t, config=cfg)
    audit = report["engineering_audit"]
    row, = audit["positive_bevel_contacts"]
    detail = audit["island_diagnostics"][0]
    assert len(pins) == 1 and detail["positive_bevel_contacts"] == [row]
    assert row["location"] == "pin" and row["xyz"] == detail["xyz"]
    assert row["diameter"] == .16 and row["min_dot_n"] == pytest.approx(.25/math.hypot(1., .25))
    assert 0 < detail["early_bearing_area"] == detail["mature_bearing_area"] == row["area_mm2"] < math.pi*.08**2
    assert report["total_contact_area_mm2"] == round(row["area_mm2"], 3)
    assert audit["status"] == "REVIEW" and "positive_bevel_contact" in audit["warnings"]


def test_guided_sites_rescue_sloping_cavity_without_advancing_plane(monkeypatch):
    # The ordinary samples either hit a side wall or miss the shared plane.
    # Only a narrow strip near +X can reach z=1.635 with a 0.012 mm cap.
    top = box(0, 0, 2.108, .6, .6, 1)
    top[:, :, 2] += .031*(top[:, :, 0]+.3)
    t = cavity(top)
    cfg = replace(CFG, on_plate=True, epic_bridge_candidates=1, enable_positive_bevel_proof=False)
    _, _, base = generate(t, replace(cfg, enable_birth_plane_guided_search=False))
    before = base["engineering_audit"]["island_diagnostics"][1]
    assert before["mode"] == "unanchored" and before["seat_rejects"]["top_seat"]["support_overlap_empty"]
    original = p.guided_birth_sites
    sites = []
    def capture(*args):
        sites.extend(original(*args))
        return sites
    monkeypatch.setattr(p, "guided_birth_sites", capture)
    _, parts, report = generate(t, cfg)
    audit = report["engineering_audit"]
    row = audit["island_diagnostics"][1]
    assert len(parts) == 1 and not audit["errors"] and row["mode"] == "mini_bridge"
    assert 8 <= len(sites) == row["guided_origin_count"] <= 12
    assert all(math.dist(q, pt) >= .04 for i, (pt, _) in enumerate(sites) for q, _ in sites[:i])
    assert any(np.array_equal(pt, row["xyz"]) for pt, _ in sites)
    x, _, z = row["xyz"]
    assert z == pytest.approx(1.608+.031*(x+.3))
    assert z < proof.print_plane(1.61172, 0., .03) == pytest.approx(1.635)
    assert z + row["depth"] >= 1.635
    assert min(audit["explicit_bridges"][0]["seat_areas_mm2"]) > 0


def test_guided_pin_rechecks_thin_site_before_committing(monkeypatch):
    t = box(0, 0, .5, .6, .6, 1)
    sites = []
    guide, route = p.guided_birth_sites, p._route_one_elbow
    engine = p.TriangleSoupEngine
    thickness, safe = engine.micro_thickness, engine.safe_micro_cap

    def record(*args):
        sites.extend(guide(*args))
        return sites

    def retry_only(*args, **kwargs):
        if not sites:
            return None, "blocked_skipped", None
        return route(*args, **kwargs)

    def thin_first(self, pt, *args, **kwargs):
        if sites and pt is sites[0][0]:
            return .01
        return thickness(self, pt, *args, **kwargs)

    def guard(self, pt, *args, **kwargs):
        if sites and pt is sites[0][0]:
            return False
        return safe(self, pt, *args, **kwargs)

    monkeypatch.setattr(p, "guided_birth_sites", record)
    monkeypatch.setattr(p, "_route_one_elbow", retry_only)
    monkeypatch.setattr(engine, "micro_thickness", thin_first)
    monkeypatch.setattr(engine, "safe_micro_cap", guard)
    pins, _, report = p.generate_deterministic_supports(t, 1.-5.018, raw_triangles=t, config=CFG)
    detail = report["engineering_audit"]["island_diagnostics"][0]
    assert len(pins) == 1 and detail["mode"] == "plate" and detail["rejects"]["backface"]
    assert np.array_equal(detail["xyz"], sites[1][0])
    assert 0 < detail["early_bearing_area"] < math.pi*pins[0].tip_radius**2


def test_cache_distinguishes_straight_slopes_and_replays_evidence(patch):
    e, s = patch
    e.tri_normals[1] = [math.sqrt(.96), 0., -.2]
    bed = p.BuildPlateContext.from_model(0., 5.018)
    pt = np.array([.03, -.03, 0.])
    calls = []
    def counted(*args, **kw):
        calls.append(1)
        return proof.seat_area(*args, **kw)
    cache = proof.TopSeatCache(counted, limit=2)
    def measure(x, birth=0., key=(0, 1)):
        b = bp.explicit_bridge(pt-.008*DOWN, pt+[x, 0., -.6], .08, .08, DOWN, -DOWN)
        assert len(b.pieces) == 1
        meta, reasons = {}, {}
        area = cache.measure(key, e, s, bed, .03, CFG, pt, DOWN, 0, next(bp.end_views(b)),
                             birth_z=birth, opposite=True, bridge_top=True, measured=meta, rejects=reasons)
        return area, meta, reasons
    vertical = measure(0.)
    tilted = measure(.09)
    assert 0 < tilted[0] < vertical[0] and measure(.09) == tilted and len(calls) == 2
    tilted[1]["positive_bevel"].clear()
    assert measure(.09)[1]["positive_bevel"]["area_mm2"] == tilted[0]
    failure = (0., {}, {"model_plane_empty": 1})
    assert measure(.09, -.03) == measure(.09, -.03) == failure and len(calls) == 3
    assert measure(0.) == vertical and len(calls) == 4  # evicted
    assert measure(0., key=(0, 2)) == vertical and len(calls) == 5
    assert len(cache.entries) == 2


@pytest.mark.parametrize("dz", [0., .008])
def test_cache_toggle_identical_output_and_bridge_audit(monkeypatch, dz):
    # Repeat each proposal. Reject the first host so a success is also replayed.
    t = cavity(bevel_box(2.1+dz))
    cfg = replace(CFG, on_plate=True, epic_bridge_candidates=1, enable_birth_plane_guided_search=False)
    plan, host, seat_fn = bp.plan_bridges, bp.host_supports, p.seat_area
    monkeypatch.setattr(bp, "plan_bridges", lambda *a, **kw: plan(*a, **kw)*2)
    def run(enabled):
        host_calls, top_calls = [], []
        def check_host(*args):
            host_calls.append(1)
            return len(host_calls) > 1 and host(*args)
        def count(*args, **kw):
            if kw.get("bridge_top"):
                top_calls.append(1)
            return seat_fn(*args, **kw)
        monkeypatch.setattr(bp, "host_supports", check_host)
        monkeypatch.setattr(p, "seat_area", count)
        pins, parts, report = generate(t, replace(cfg, enable_top_seat_cache=enabled))
        report.pop("timing_sec")
        json.dumps(report, allow_nan=False)
        return (pins, parts, report), len(top_calls)
    cached, hits = run(True)
    uncached, total = run(False)
    assert cached == uncached and 0 < hits < total
    audit = cached[2]["engineering_audit"]
    detail = audit["island_diagnostics"][1]
    if dz:
        assert detail["mode"] == "unanchored" and not audit["positive_bevel_contacts"]
        assert detail["seat_rejects"]["top_seat"]["support_overlap_empty"] > 0
        assert "positive_bevel_contact" not in audit["warnings"]
    else:
        row, = audit["positive_bevel_contacts"]
        assert row["location"] == "top_seat" and detail["positive_bevel_contacts"] == [row]
        areas = audit["explicit_bridges"][0]["seat_areas_mm2"]
        assert 0 < row["area_mm2"] == areas[0] < math.pi*.09**2
        assert detail["early_bearing_area"] == detail["mature_bearing_area"] == min(areas)
        assert audit["status"] == "REVIEW" and "positive_bevel_contact" in audit["warnings"]
