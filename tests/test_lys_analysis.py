"""Unit tests for Task 2 geometry probes, transforms, and pairing."""
from __future__ import annotations

import numpy as np

from mini_support.analysis.baseline_stats import one_to_one_match_tips
from mini_support.analysis.lys_scanner import _is_brace_record, classify_entry
from mini_support.geometry.mesh_analysis import MeshQueryEngine
from mini_support.geometry.transforms import extract_resin_shrink_scale, object_to_scene


def _make_box_mesh(sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float64)
    # Outward-oriented triangles
    f = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],  # front
        [2, 3, 7], [2, 7, 6],  # back
        [1, 2, 6], [1, 6, 5],  # right
        [3, 0, 4], [3, 4, 7],  # left
    ], dtype=np.int32)
    return v, f


def test_box_ray_thickness_and_slice_area() -> None:
    verts, faces = _make_box_mesh(4.0, 6.0, 2.0)
    eng = MeshQueryEngine(verts, faces, grid_res=8)
    thick = eng.ray_thickness(np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]))
    assert thick is not None and abs(thick - 2.0) < 1e-4

    total, local = eng.slice_area_and_local_component(0.0, (0.0, 0.0))
    assert abs(total - 24.0) < 1e-3
    assert abs(local - 24.0) < 1e-3


def test_shrink_scale_isolation() -> None:
    scene = {
        "resins": {
            "selectedId": "r1",
            "byId": {
                "r1": {
                    "shrinkScaleX": {"value": 100.54, "unit": "%"},
                    "shrinkScaleY": {"value": 100.54, "unit": "%"},
                    "shrinkScaleZ": {"value": 100, "unit": "%"},
                }
            },
        }
    }
    sx, sy, sz = extract_resin_shrink_scale(scene)
    assert abs(sx - 1.0054) < 1e-9
    assert abs(sy - 1.0054) < 1e-9
    assert abs(sz - 1.0) < 1e-9

    verts, _ = _make_box_mesh(2.0, 2.0, 2.0)
    pts, dz = object_to_scene(
        np.array([[0.0, 0.0, -1.0]]),
        {"x": 0.0, "y": 0.0, "z": 0.0},
        {"x": 0.0, "y": 0.0, "z": 10.0},
        {"x": 1.0, "y": 1.0, "z": 1.0},
        verts,
    )
    assert abs(dz - 11.0) < 1e-9
    assert abs(pts[0, 2] - 10.0) < 1e-9


def test_classify_and_brace_filter() -> None:
    studio, tier, domain, pk = classify_entry(
        r"/samples/studio_pack/WTB.rar",
        r"PS SKELETAL GUARD\THIN PS\LYS SKELETAL GUARD 2 PS.lys",
    )
    assert studio == "highlands_wtb"
    assert tier == "Thin"
    assert domain == "miniature"
    assert pk is not None and "thin ps" not in pk

    assert _is_brace_record({"type": 0, "parentTipId": None}) is True
    assert _is_brace_record({"type": 1, "parentTipId": "s10"}) is True
    assert _is_brace_record({"type": 1, "parentTipId": None}) is False
    assert _is_brace_record({"type": "support", "parentTipId": None}) is False


def test_one_to_one_match_prevents_reuse() -> None:
    a = [{"xyz": [0.0, 0.0, 0.0], "pd": 0.3}, {"xyz": [0.05, 0.0, 0.0], "pd": 0.3}]
    b = [{"xyz": [0.01, 0.0, 0.0], "pd": 0.2}]
    res = one_to_one_match_tips(a, b, max_dist=0.25)
    assert res["matched"] == 1
