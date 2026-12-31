"""Unit tests for physics-based SLA peel & orientation advisor."""
from __future__ import annotations

import numpy as np

from mini_support.generator.orientation_advisor import recommend_orientations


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


def test_flat_plate_prefers_tilted_orientation_for_lower_peel() -> None:
    # A wide flat slab (20 x 20 x 2 mm) lying flat has huge 400 mm^2 peak peel & jump!
    slab = _box_tris(0.0, 0.0, 0.0, 20.0, 20.0, 2.0)
    res = recommend_orientations(slab, top_k=3, refine_top_n=8, dz_mm=0.4, pixel_mm=0.4)
    base = res["baseline_original"]
    best = res["top_recommendations"][0]

    assert base["peak_area_mm2"] > 350.0
    assert best["tilt_from_z_deg"] >= 25.0, "Flat slab should be tilted to slash peak peel area"
    assert best["peak_area_mm2"] < base["peak_area_mm2"] * 0.60
    assert best["composite_score"] < base["composite_score"]
