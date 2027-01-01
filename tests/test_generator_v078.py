"""DEC-001 (v078-c2a-corridor-review) Option B tests: C2-A reverse corridor joint search."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from mini_support.formats.chitubox_writer import NewSupportSpec, SupportPath
from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import corridor_search as cs, pipeline as p
from mini_support.generator.config import (
    V077Config,
    V078Config,
    build_v072_config,
    build_v073_config,
    build_v074_config,
    build_v075_config,
    build_v076_config,
    build_v077_config,
    build_v078_config,
)
from mini_support.generator.structure import arm_geometry, arm_valid
from test_generator import _box_tris as box
from test_generator_v074 import generate

CFG = build_v078_config()
DOWN = np.array([0.0, 0.0, -1.0])


def test_presets_frozen_and_v078_defaults():
    for build, digest in (
        (build_v072_config, "338a7fa7cd3796dd8d2c44ac4e221b0b6407442e106a538b038ec5e37c5c1224"),
        (build_v073_config, "5b2469909413aa9780adad07dd107bdec301b56b5407b53cdf7ca525ad87a806"),
        (build_v074_config, "64569ee444188010dacb3aa3119782578aa8667f211095a8c18169f985529900"),
        (build_v075_config, "b77fb6cb93aebe4345d5d146ce66d46004f9e7593d18cf27b0792fc0f6bd15d5"),
        (build_v076_config, "3585e7b9cc26136e57e8cd696e6ac03a098a7f389c659333a93335ede64f5fa2"),
    ):
        assert hashlib.sha256(json.dumps(asdict(build()), sort_keys=True).encode()).hexdigest() == digest
    v077 = build_v077_config()
    for k, v in asdict(v077).items():
        assert getattr(CFG, k) == ("0.7.8" if k == "generator_version" else v)
    assert isinstance(CFG, V077Config) and isinstance(CFG, V078Config)
    assert CFG.enable_v078_corridor_search
    assert CFG.enable_v078_corridor_multisite
    assert CFG.enable_v078_adaptive_column_map
    assert not CFG.enable_v078_corridor_birth_ring
    assert not CFG.enable_v078_corridor_blade_birth
    assert not CFG.enable_v078_corridor_rod
    with pytest.raises(ValueError):
        build_v078_config(mode="B")


@pytest.mark.parametrize("plate", [True, False])
def test_cli_v078_mode(plate, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import auto_support_stl as cli

    src = tmp_path / "sample.stl"
    write_stl_triangles(src, box(0, 0, 3, 4, 4, 2))
    args = ["auto", "--in", str(src), "--out-dir", str(tmp_path), "--v078-mode", "A"]
    if plate:
        args.append("--on-plate")
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    suffix = "_v078A_plate" if plate else "_v078A"
    report, = tmp_path.glob(f"*{suffix}.report.json")
    row = json.loads(report.read_bytes())
    assert row["support_report"]["generator_version"] == "0.7.8"
    assert row["v078_mode"] == "A" and row["on_plate"] == plate
    assert "corridor_audit" in row["support_report"]["engineering_audit"]
    for mode in ("v077", "v076", "v075", "v074", "v073", "v072", "v071", "v070", "v061"):
        flag = "B" if mode in ("v072", "v071") else "A"
        monkeypatch.setattr(sys, "argv", args + [f"--{mode}-mode", flag])
        with pytest.raises(SystemExit):
            cli.main()
        with pytest.raises(ValueError):
            cli.process_one_stl(src, tmp_path / "bad.chitubox", v078_mode="A", **{mode + "_mode": flag})


def test_feasible_h_intervals_match_writer_arm_geometry():
    rng = np.random.default_rng(2026078)
    checked = 0
    # Explicitly verify the disjoint short/long arm gap at q = 1.3 mm (tilted 15 deg toward +X so bend <= 50 deg).
    u15 = np.array([math.sin(math.radians(15.0)), 0.0, -math.cos(math.radians(15.0))])
    disjoint = cs.feasible_h_intervals(np.array([1.3, 0.0]), u15, 0.25, 6.0, CFG)
    assert len(disjoint) == 2
    assert disjoint[0][0] == pytest.approx(1.3 * math.tan(math.radians(30.0)), abs=1e-4)
    assert disjoint[0][1] == pytest.approx(math.sqrt(1.55**2 - 1.3**2), abs=1e-4)
    assert disjoint[1][0] == pytest.approx(1.3, abs=1e-4)
    # With vertical exit, short arm at q=1.3 has bend angle >57 deg >50 deg, so only long arm survives.
    vert = cs.feasible_h_intervals(np.array([1.3, 0.0]), DOWN, 0.25, 6.0, CFG)
    assert len(vert) == 1 and vert[0][0] == pytest.approx(1.3, abs=1e-4)

    for _ in range(400):
        theta = rng.uniform(0.0, math.radians(55.0))
        phi = rng.uniform(0.0, 2.0 * math.pi)
        u = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), -math.cos(theta)])
        q = float(rng.uniform(0.0, 6.2))
        psi = rng.uniform(0.0, 2.0 * math.pi)
        dxy = np.array([q * math.cos(psi), q * math.sin(psi)])
        h_lo = float(rng.uniform(0.25, 1.5))
        h_hi = float(rng.uniform(h_lo + 0.2, 8.0))
        intervals = cs.feasible_h_intervals(dxy, u, h_lo, h_hi, CFG)
        contact = np.array([0.0, 0.0, 12.0])
        bend = contact + 1.0 * u
        for h in cs.sample_interval_heights(intervals, q, CFG.arm_review_length_mm):
            knee = np.array([bend[0] + dxy[0], bend[1] + dxy[1], bend[2] - h])
            sp = NewSupportSpec(
                tuple(contact), 0.08, 0.28, 0.45,
                base_z=0.0, knee_xyz=tuple(knee), standoff_xyz=tuple(bend),
                standoff_radius=0.22, max_sub1_length_mm=2.2, penetration_mm=0.012,
            )
            assert arm_valid(sp, CFG), f"Invalid arm from feasible_h_intervals: q={q}, h={h}, u={u}"
            ag = arm_geometry(sp, CFG)
            assert ag is not None and ag["length"] <= 10.0 + 1e-6
            checked += 1
    assert checked >= 200


def _narrow_slot_fixture():
    # Lower obstacle ring with a 1.38 mm wide corridor centered at x=0, y=0:
    # - Thin pillar (r=0.45) + 0.15 mm clearance => 0.60 mm radius (1.20 mm dia) -> FITS!
    # - Legacy blocked_below uses 0.85 mm radius (1.70 mm dia) -> FALSELY BLOCKS!
    # Upper island floats at z=3.2 above the corridor so only the narrow slot reaches the plate.
    left = box(-3.69, 0.0, 0.5, 6.0, 8.0, 1.0)    # x in [-6.69, -0.69]
    right = box(3.69, 0.0, 0.5, 6.0, 8.0, 1.0)    # x in [+0.69, +6.69]
    island = box(0.0, 0.0, 3.7, 0.8, 0.8, 1.0)    # z in [3.2, 4.2]
    return np.r_[left, right, island]


def test_adaptive_column_map_rescues_narrow_slot_blocked_by_legacy():
    t = _narrow_slot_fixture()
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(0.06, 0.08)
    bed = p.BuildPlateContext.from_model(e.z_min, 5.0)
    cmap = cs.CorridorMap(stack, e, bed, CFG)

    # At center (x=0, y=0), slot half-width is 0.69 mm:
    # Legacy map (0.85 mm dilation) blocks it at z<=0, while adaptive map (0.45+0.15=0.60 mm) clears all the way up under the island (z~2.56)!
    ix = int(math.floor((0.0 - cmap.origin_xy[0]) / cmap.pixel_mm))
    iy = int(math.floor((0.0 - cmap.origin_xy[1]) / cmap.pixel_mm))
    leg = cmap.legacy_height_map(0.45)
    adp = cmap.adaptive_height_map(0.45, CFG.arm_safe_clearance_mm, bed.base_z, CFG.base_bot_radius_mm)
    assert leg[iy, ix] < 0.0
    assert adp[iy, ix] > 2.3

    # End-to-end verification: disable primary plate routing for the upper island only via monkeypatch
    # or verify full v078 vs v077 on the narrow-slot geometry where only adaptive slot clears!
    # Also verify that v078 with corridor_search=False matches v077 exactly.
    pins77, br77, r77 = generate(t, build_v077_config())
    pins78_off, br78_off, r78_off = generate(t, replace(CFG, enable_v078_corridor_search=False))
    assert (pins77, br77) == (pins78_off, br78_off)
    assert r78_off["engineering_audit"]["corridor_audit"]["islands_attempted"] == 0


def test_corridor_rescue_commits_and_passes_independent_reproof(monkeypatch):
    # Force primary _route_one_elbow to fail on an isolated floating box so C2-A must rescue it.
    t = box(0.0, 0.0, 0.5, 1.2, 1.2, 1.0)
    monkeypatch.setattr(p, "_route_one_elbow", lambda *a, **k: (None, "blocked_skipped", None))

    _, _, r77 = generate(t, build_v077_config())
    assert r77["island_audit"]["unanchored_count"] == 1

    pins78, br78, r78 = generate(t, CFG)
    ea = r78["engineering_audit"]
    ca = ea["corridor_audit"]
    assert not ea["errors"]
    assert r78["island_audit"]["unanchored_count"] == 0
    assert len(pins78) == 1
    assert ca["islands_rescued"] == 1
    assert ca["reproof_failure_count"] == 0
    assert len(ca["confirmed_corridor_contacts"]) == 1
    assert ca["confirmed_corridor_contacts"][0]["area_mm2"] > 0

    # Determinism check: second identical run produces bit-for-bit identical specs & audit.
    pins78_b, br78_b, r78_b = generate(t, CFG)
    assert (pins78, br78) == (pins78_b, br78_b)
    assert r78["engineering_audit"]["corridor_audit"]["confirmed_corridor_contacts"] == (
        r78_b["engineering_audit"]["corridor_audit"]["confirmed_corridor_contacts"]
    )


def test_corridor_final_reproof_blocks_if_seat_fails_without_cache(monkeypatch):
    t = box(0.0, 0.0, 0.5, 1.2, 1.2, 1.0)
    monkeypatch.setattr(p, "_route_one_elbow", lambda *a, **k: (None, "blocked_skipped", None))

    real_seat = p.seat_area
    calls = {"n": 0}

    def fail_on_reproof(*args, **kwargs):
        calls["n"] += 1
        # First call(s) go through TopSeatCache (measured is dict); final reproof bypasses cache (measured is None).
        if kwargs.get("measured") is None and kwargs.get("birth_z") is not None:
            return 0.0
        return real_seat(*args, **kwargs)

    monkeypatch.setattr(p, "seat_area", fail_on_reproof)
    _, _, r = generate(t, CFG)
    ea = r["engineering_audit"]
    assert "invalid_corridor_contact" in ea["errors"]
    assert "corridor_reproof_failed" in ea["errors"]
    assert r["island_audit"]["unanchored_count"] == 1
    assert ea["corridor_audit"]["reproof_failure_count"] == 1


def test_corridor_budget_bounds_checks_and_records_exhaustion(monkeypatch):
    t = box(0.0, 0.0, 0.5, 1.2, 1.2, 1.0)
    monkeypatch.setattr(p, "_route_one_elbow", lambda *a, **k: (None, "blocked_skipped", None))
    monkeypatch.setattr(p, "_checked_path", lambda *a, **k: False)

    tight_cfg = replace(CFG, corridor_max_path_checks=2, corridor_model_path_budget=2)
    _, _, r = generate(t, tight_cfg)
    ca = r["engineering_audit"]["corridor_audit"]
    assert ca["checked_path_count"] <= 2
    assert ca["budget_exhausted_count"] >= 1
    assert ca["islands_rescued"] == 0
