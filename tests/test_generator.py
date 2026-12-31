"""Unit tests for Task 3 v0.3: 0.03mm fine minima, island audit, mini-bridge rescue, planar Warren truss."""
from __future__ import annotations

import numpy as np

from mini_support.generator.mesh_ops import TriangleSoupEngine
from mini_support.generator.pipeline import generate_deterministic_supports


def _box_tris(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> np.ndarray:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = np.array([
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ], dtype=np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return v[f]


def test_two_disjoint_islands_zero_clipping_and_planar_truss() -> None:
    body = _box_tris(0.0, 0.0, 12.0, 5.0, 5.0, 8.0)
    blade = _box_tris(8.0, 0.0, 10.2, 4.0, 1.5, 0.4)
    tris = np.concatenate([body, blade], axis=0)
    engine = TriangleSoupEngine(tris, grid_res=16)

    specs_std, braces_std, rep_std = generate_deterministic_supports(tris, plate_z=0.0, tier="Standard")
    specs_thin, braces_thin, rep_thin = generate_deterministic_supports(tris, plate_z=0.0, tier="Thin")

    assert rep_std["island_audit"]["passed"] is True
    assert rep_std["island_audit"]["unanchored_count"] == 0
    assert rep_std["truss_audit"]["xy_edge_crossings"] == 0
    assert rep_std["truss_audit"]["pillar_interferences"] == 0
    assert rep_std["brace_per_support"] <= 6.0
    assert rep_thin["island_audit"]["passed"] is True
    assert rep_thin["truss_audit"]["xy_edge_crossings"] == 0
    assert len(braces_std) > 0 and len(braces_thin) > 0

    body_r = max(s.tip_radius for s in specs_std if abs(s.contact_xyz[0]) <= 3.0)
    blade_r = min(s.tip_radius for s in specs_std if abs(s.contact_xyz[0] - 8.0) <= 3.0)
    assert blade_r < body_r

    for sp in specs_std:
        assert sp.knee_xyz is not None
        p_top = np.array([sp.knee_xyz[0], sp.knee_xyz[1], sp.knee_xyz[2]])
        p_bot = np.array([sp.knee_xyz[0], sp.knee_xyz[1], 1.0])
        assert engine.segment_is_clear(p_top, p_bot, radius=sp.pillar_radius, start_trim=0.0)
    for br in braces_std:
        if br.kind == "brace":
            assert engine.segment_is_clear(np.array(br.p1), np.array(br.p2), radius=br.radius, start_trim=0.0)


def test_fine_003mm_tooth_detected_by_morse_minima() -> None:
    # A tiny 0.14 x 0.14 mm fang protruding 0.08 mm below a wide upper jaw (would vanish in 0.12mm grid!).
    jaw = _box_tris(0.0, 0.0, 10.5, 6.0, 4.0, 1.0)            # z = 10.0 .. 11.0
    tooth = _box_tris(1.5, 0.0, 9.95, 0.14, 0.14, 0.14)       # z = 9.88 .. 10.02 (0.12 mm below jaw)
    tris = np.concatenate([jaw, tooth], axis=0)
    eng = TriangleSoupEngine(tris, grid_res=16)

    minima = eng.find_fine_mesh_minima(print_layer_mm=0.03)
    assert any(
        abs(m["point"][0] - 1.5) < 0.2 and abs(m["point"][2] - 9.88) < 0.05
        for m in minima
    ), f"Expected 0.14mm tooth minimum at (1.5, 0, 9.88), got {minima}"


def test_trapped_cavity_island_rescued_by_mini_bridge_and_audited() -> None:
    # Wide lower plate (24 x 24 x 2 at z=5..7) completely blocks build plate directly under
    # a small hanging tooth/peg at (0, 0, z=9.5..11.5) inside a roofed cavity!
    lower = _box_tris(0.0, 0.0, 6.0, 24.0, 24.0, 2.0)         # z = 5..7
    peg = _box_tris(0.0, 0.0, 10.5, 1.2, 1.2, 2.0)            # z = 9.5..11.5 (trapped above lower!)
    tris = np.concatenate([lower, peg], axis=0)

    specs, all_braces, rep = generate_deterministic_supports(tris, plate_z=0.0, tier="Thin", print_layer_mm=0.03)
    audit = rep["island_audit"]
    assert audit["passed"] is True
    assert audit["unanchored_count"] == 0
    # Either rescued by wide elbow OR mini_bridge, peg at (0, 0, 9.5) must be anchored!
    has_peg_anchor = (
        any(abs(s.contact_xyz[0]) < 1.5 and abs(s.contact_xyz[2] - 9.5) < 0.5 for s in specs)
        or any(b.kind == "mini_bridge" and abs(b.p1[0]) < 1.5 and abs(b.p1[2] - 9.5) < 0.5 for b in all_braces)
    )
    assert has_peg_anchor
