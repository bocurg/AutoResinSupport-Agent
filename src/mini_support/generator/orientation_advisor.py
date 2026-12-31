"""Physics-based SLA/MSLA peel & orientation advisor (2-stage coarse-to-fine).

Evaluates candidate tilt orientations against hard SLA release physics:
1. Peak single-layer cross-section area (max A(z)) -> primary peel force driver.
2. Maximum layer-to-layer area jump (max dA) -> prevents sudden pancake tear/layer lines.
3. Exact disconnected island count -> fewer mandatory anchors & lower drop risk.
4. Steep downward overhang area (nz <= -0.65) -> directly governs total support marks.
5. Downward-open suction cup detection (enclosed interior air pockets sealed above).
6. Print height -> keeps print time and pillar slenderness practical.
7. Optional front-axis protection (e.g. ``-Y`` or ``+Y``) so supports stay off the face/front.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time
from typing import Any

import numpy as np
from scipy import ndimage

from ..geometry.transforms import axis_rotation
from .mesh_ops import TriangleSoupEngine


@dataclass(frozen=True)
class OrientationCandidate:
    rx_deg: float
    ry_deg: float
    rz_deg: float = 0.0
    label: str = ""

    def rotation_matrix(self) -> np.ndarray:
        rx = axis_rotation(0, math.radians(self.rx_deg))
        ry = axis_rotation(1, math.radians(self.ry_deg))
        rz = axis_rotation(2, math.radians(self.rz_deg))
        return rz @ ry @ rx


@dataclass
class OrientationEvaluation:
    rx_deg: float
    ry_deg: float
    rz_deg: float
    tilt_from_z_deg: float
    peak_area_mm2: float
    max_area_jump_mm2: float
    island_count: int
    overhang_area_mm2: float
    suction_cup_layers: int
    suction_cup_max_mm2: float
    print_height_mm: float
    front_downward_penalty: float
    composite_score: float
    is_original: bool = False
    notes: str = ""


def _parse_axis_vec(axis_str: str | None) -> np.ndarray | None:
    if not axis_str or axis_str.lower() in ("none", "auto"):
        return None
    table = {
        "+x": (1.0, 0.0, 0.0), "x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
        "+y": (0.0, 1.0, 0.0), "y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0),
        "+z": (0.0, 0.0, 1.0), "z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
    }
    key = axis_str.strip().lower()
    if key not in table:
        raise ValueError(f"Unsupported front axis {axis_str!r}; use +X/-X/+Y/-Y/+Z/-Z/none")
    return np.array(table[key], dtype=np.float64)


def _generate_candidate_grid(front_vec: np.ndarray | None) -> list[OrientationCandidate]:
    """Generate ~60 well-spaced physical tilt candidates (0 deg upright + 15..75 deg rings)."""
    cands: list[OrientationCandidate] = [OrientationCandidate(0.0, 0.0, 0.0, "original")]
    # Pitch/roll grid covering 15..70 deg tilts cleanly in CHITUBOX-friendly 5-deg increments.
    # For each azimuth (8 directions) x tilt ring (15, 30, 45, 55, 65 deg):
    rings = [15.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    azimuths = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    seen: set[tuple[int, int]] = {(0, 0)}

    for tilt in rings:
        for az in azimuths:
            rad = math.radians(az)
            # Small-to-moderate Rx, Ry decomposition matching clean tilt direction
            rx = round(tilt * math.cos(rad) / 5.0) * 5.0
            ry = round(tilt * math.sin(rad) / 5.0) * 5.0
            key = (int(rx), int(ry))
            if key in seen:
                continue
            seen.add(key)
            cand = OrientationCandidate(float(rx), float(ry), 0.0)
            if front_vec is not None:
                # Skip poses that point the user's designated front face straight down!
                rf = cand.rotation_matrix() @ front_vec
                if rf[2] < -0.20:
                    continue
            cands.append(cand)
    return cands


def spherical_candidates(front_vec=None):
    """Sample the build direction in model space. R[2] is that unit vector.

    Choose the yaw-free XYZ decomposition so --rx and --ry reproduce the pose.
    """
    result = []
    for tilt in (0,15,30,40,50,60,70,80,90,100,110,120,130,135,140,150,165,180):
        theta = math.radians(tilt)
        for az in range(0,360,360 if tilt in (0,180) else 45):
            phi = math.radians(az)
            up = np.array([-math.sin(theta)*math.sin(phi),
                           math.sin(theta)*math.cos(phi), math.cos(theta)])
            horizontal = math.hypot(up[1],up[2])
            x = (np.array([horizontal,-up[0]*up[1]/horizontal,-up[0]*up[2]/horizontal])
                 if horizontal > 1e-10 else np.array([0.,0.,-np.sign(up[0])]))
            matrix = np.stack([x,np.cross(up,x),up])
            rx = math.atan2(matrix[2,1],matrix[2,2]) if horizontal > 1e-10 else 0.
            ry = math.atan2(-matrix[2,0],horizontal)
            if front_vec is not None and tilt and (matrix@front_vec)[2] < -.20:
                continue
            result.append(OrientationCandidate(round(math.degrees(rx),9),
                                               round(math.degrees(ry),9)))
    return result


def _group(c):
    z = c.rotation_matrix()[2,2]
    return 0 if z >= math.cos(math.radians(70))-1e-8 else 1 if z > -.34 else 2


def _diverse(coarse, count):
    groups = [[c for _,c in coarse if _group(c)==g] for g in range(3)]
    chosen = [OrientationCandidate(0.,0.)]
    while any(groups) and len(chosen) <= max(3,count):
        for group in groups:
            while group:
                c = group.pop(0)
                if all(c.rotation_matrix()[2] @ old.rotation_matrix()[2] <
                       math.cos(math.radians(14)) for old in chosen):
                    chosen.append(c)
                    break
            if len(chosen) > max(3,count):
                break
    return [(c,i==0) for i,c in enumerate(chosen)]


def _coarse_screen(
    tris: np.ndarray,
    cands: list[OrientationCandidate],
    front_vec: np.ndarray | None,
    max_sample_tris: int = 20000,
) -> list[tuple[float, OrientationCandidate]]:
    """Fast vectorized screening using overhang area, Z-band area spread, height, and front protection."""
    n = len(tris)
    if n > max_sample_tris:
        step = max(1, n // max_sample_tris)
        sub = tris[::step]
        area_scale = float(n) / len(sub)
    else:
        sub = tris
        area_scale = 1.0

    v0 = sub[:, 0, :]
    e1 = sub[:, 1, :] - v0
    e2 = sub[:, 2, :] - v0
    raw_n = np.cross(e1, e2)
    norms = np.linalg.norm(raw_n, axis=1)
    valid = norms > 1e-12
    areas = 0.5 * norms[valid] * area_scale
    unit_n = raw_n[valid] / norms[valid, None]
    centroids = sub[valid].mean(axis=1)
    # Center mesh for rotation speed
    center = centroids.mean(axis=0)
    cen_rel = centroids - center

    raw_metrics = []
    for c in cands:
        R = c.rotation_matrix()
        rn = unit_n @ R.T
        rz_c = cen_rel @ R[2, :]  # rotated Z coordinate of centroids
        z_span = float(rz_c.max() - rz_c.min())

        # Steep overhang area (nz <= -0.65) + severe flat ceiling penalty (nz <= -0.92)
        oh_area = float(areas[rn[:, 2] <= -0.65].sum())
        flat_area = float(areas[rn[:, 2] <= -0.92].sum())

        # Proxy for peak Z-slice concentration: max surface area falling in any 1.0 mm Z bin.
        n_bins = max(4, int(math.ceil(z_span / 1.0)))
        hist, _ = np.histogram(rz_c, bins=n_bins, weights=areas)
        z_peak = float(hist.max()) if len(hist) else 0.0

        front_pen = 0.0
        if front_vec is not None:
            rf = R @ front_vec
            # Prefer front_vec pointing slightly upward (rf[2] > 0.25) so supports hit the back!
            front_pen = max(0.0, 0.35 - float(rf[2]))

        raw_metrics.append((oh_area, flat_area, z_peak, z_span, front_pen, c))

    # Normalize each term by median across candidates for scale-invariant screening.
    def _med(idx: int) -> float:
        vals = [m[idx] for m in raw_metrics if m[idx] > 1e-6]
        return float(np.median(vals)) if vals else 1.0

    m_oh, m_fl, m_pk, m_ht = _med(0), _med(1), _med(2), _med(3)
    scored: list[tuple[float, OrientationCandidate]] = []
    for oh, fl, pk, ht, fp, c in raw_metrics:
        s = (
            1.2 * (oh / m_oh)
            + 0.8 * (fl / max(m_fl, m_oh * 0.1))
            + 1.0 * (pk / m_pk)
            + 0.35 * (ht / m_ht)
            + 1.8 * fp
        )
        scored.append((s, c))
    scored.sort(key=lambda x: x[0])
    return scored


def _exact_evaluate_orientation(
    tris: np.ndarray,
    cand: OrientationCandidate,
    front_vec: np.ndarray | None,
    *,
    dz_mm: float = 0.28,
    pixel_mm: float = 0.20,
    is_original: bool = False,
    seating=None,
) -> OrientationEvaluation:
    R = cand.rotation_matrix()
    rot_tris = tris @ R.T
    engine = TriangleSoupEngine(rot_tris, grid_res=24)
    stack = engine.analyze_layer_stack(dz_mm=dz_mm, pixel_mm=pixel_mm)

    solid = stack["solid_3d"]
    px_area = pixel_mm * pixel_mm
    layer_areas = solid.sum(axis=(1, 2)).astype(np.float64) * px_area
    peak_area = float(layer_areas.max()) if len(layer_areas) else 0.0
    if len(layer_areas) > 0:
        # Prepend 0.0 (air below supports!) so a flat bottom slab's 0 -> A0 shock is captured!
        jumps = np.diff(np.concatenate(([0.0], layer_areas)))
        max_jump = float(np.maximum(jumps, 0.0).max())
    else:
        max_jump = 0.0

    island_count = len(stack["island_births"])
    oh_area = float(engine.tri_areas[engine.tri_normals[:, 2] <= -0.65].sum())
    height = float(engine.z_max - engine.z_min)

    # Suction cup detection: enclosed interior air pockets (holes) in layer k whose solid roof
    # already existed at layer k-1 (sealed top / open downward toward vat -> creates vacuum pull!).
    cup_layers = 0
    cup_max_mm2 = 0.0
    for k in range(1, len(solid)):
        filled = ndimage.binary_fill_holes(solid[k])
        holes = filled & (~solid[k])
        if not holes.any():
            continue
        # True cup if the interior hole overlaps solid on previous layer (sealed ceiling above!)
        # or persists from an already-sealed pocket.
        sealed = holes & (solid[k - 1] | ndimage.binary_fill_holes(solid[k - 1]))
        pix = int(sealed.sum())
        if pix >= 4:
            a = pix * px_area
            if a >= 0.4:
                cup_layers += 1
                if a > cup_max_mm2:
                    cup_max_mm2 = a

    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
    front_pen = 0.0
    if front_vec is not None:
        rf = R @ front_vec
        front_pen = max(0.0, 0.30 - float(rf[2]))

    if seating is not None:
        # A broad, locally smooth underside has a larger eroded interior at
        # the first few planes. Single-pixel islands cannot supply that seat.
        lower = solid[:max(1,round(.6/dz_mm))]
        smooth = max((ndimage.binary_erosion(m).sum()*px_area for m in lower), default=0.)
        fragile = sum(b.area_mm2 < max(.12,4*px_area) for b in stack["island_births"])
        seating.append((float(smooth/max(peak_area,px_area)),int(fragile)))

    return OrientationEvaluation(
        rx_deg=cand.rx_deg,
        ry_deg=cand.ry_deg,
        rz_deg=cand.rz_deg,
        tilt_from_z_deg=round(tilt_deg, 1),
        peak_area_mm2=round(peak_area, 2),
        max_area_jump_mm2=round(max_jump, 2),
        island_count=island_count,
        overhang_area_mm2=round(oh_area, 2),
        suction_cup_layers=cup_layers,
        suction_cup_max_mm2=round(cup_max_mm2, 2),
        print_height_mm=round(height, 2),
        front_downward_penalty=round(front_pen, 3),
        composite_score=0.0,
        is_original=is_original,
    )


def recommend_orientations(
    triangles: np.ndarray,
    *,
    top_k: int = 5,
    refine_top_n: int = 12,
    front_axis: str | None = None,
    dz_mm: float = 0.28,
    pixel_mm: float = 0.20,
    allow_invert: bool | None = False,
) -> dict[str, Any]:
    """Run 2-stage physical peel & orientation optimization and return ranked Top-K recommendations."""
    t0 = time.time()
    front_vec = _parse_axis_vec(front_axis)
    # Pre-v074 callers pass None to preserve the original grid and score.
    spherical = allow_invert is not None
    cands = spherical_candidates(front_vec) if spherical else _generate_candidate_grid(front_vec)

    # Stage 1: Coarse screen all candidates (~0.3s)
    coarse = _coarse_screen(triangles, cands, front_vec)
    t_coarse = time.time()

    # Select diverse finalists (ensure >= 15 deg angular separation between finalists + always include original!).
    orig = OrientationCandidate(0.0, 0.0, 0.0, "original")
    finalists: list[tuple[OrientationCandidate, bool]] = [(orig, True)]
    chosen_Rs = [orig.rotation_matrix()]

    for _, cand in (() if spherical else coarse):
        if len(finalists) >= refine_top_n + 1:
            break
        if cand.rx_deg == 0.0 and cand.ry_deg == 0.0 and cand.rz_deg == 0.0:
            continue
        R = cand.rotation_matrix()
        # Check angular distance from already-picked finalists (trace formula).
        too_similar = False
        for R0 in chosen_Rs[1:]:
            tr = float(np.trace(R.T @ R0))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
            if ang < 14.0:
                too_similar = True
                break
        if too_similar:
            continue
        finalists.append((cand, False))
        chosen_Rs.append(R)

    if spherical:
        finalists = _diverse(coarse,refine_top_n)
    seating = []
    # Stage 2: Exact 3D rasterized slice peel evaluation on finalists!
    # Decimate mesh cleanly ONLY if > 250k tris? No, TriangleSoupEngine slices 950k tris in 0.4s at dz=0.12,
    # so at dz=0.28 / pixel=0.20 it takes ~0.18s per orientation (~2s for 12 orientations) on FULL mesh!
    # Adaptive slice resolution so large models (70-200 mm) stay fast and bounded in RAM.
    spans = triangles.reshape(-1, 3).max(axis=0) - triangles.reshape(-1, 3).min(axis=0)
    max_span = float(spans.max())
    eff_px = max(pixel_mm, max_span / 200.0)
    eff_dz = max(dz_mm, max_span / 160.0)

    evals: list[OrientationEvaluation] = []
    for cand, is_orig in finalists:
        evals.append(
            _exact_evaluate_orientation(
                triangles, cand, front_vec, dz_mm=eff_dz, pixel_mm=eff_px, is_original=is_orig,
                **({"seating":seating} if spherical else {})
            )
        )

    # Score normalized by median across finalists (scale-invariant, prevents flat-slab height distortion!).
    base = evals[0]
    def _med_ev(vals: list[float], floor: float) -> float:
        arr = [v for v in vals if v > 1e-6]
        return max(floor, float(np.median(arr))) if arr else floor

    m_peak = _med_ev([e.peak_area_mm2 for e in evals], 1.0)
    m_jump = _med_ev([e.max_area_jump_mm2 for e in evals], 0.5)
    m_isl = _med_ev([float(e.island_count) for e in evals], 1.0)
    m_oh = _med_ev([e.overhang_area_mm2 for e in evals], 1.0)
    m_ht = _med_ev([e.print_height_mm for e in evals], 1.0)

    b_peak = max(base.peak_area_mm2, 1.0)
    b_jump = max(base.max_area_jump_mm2, 0.5)

    for i,ev in enumerate(evals):
        cup_pen = 0.0 if ev.suction_cup_layers == 0 else (0.25 + 0.02 * ev.suction_cup_layers)
        ev.composite_score = round(
            0.32 * (ev.peak_area_mm2 / m_peak)
            + 0.24 * (ev.max_area_jump_mm2 / m_jump)
            + 0.20 * (ev.overhang_area_mm2 / m_oh)
            + 0.14 * (ev.island_count / m_isl)
            + 0.10 * (ev.print_height_mm / m_ht)
            + cup_pen
            + 0.50 * ev.front_downward_penalty,
            4,
        )
        tags = []
        if spherical:
            smooth, fragile = seating[i]
            # A back-down alternative is useful when its broad smooth seat
            # actually reduces overhang. Do not rerank the upright candidates.
            back_cost = (.14*(ev.overhang_area_mm2/m_oh-1.)-.28*smooth
                         if ev.tilt_from_z_deg>90 else 0.)
            ev.composite_score = round(ev.composite_score + .12*fragile/m_isl - .08*smooth + back_cost, 4)
            if ev.tilt_from_z_deg > 90:
                tags.append("翻面候选" if allow_invert else "翻面候选，需人工启用")
            if fragile:
                tags.append(f"细小孤岛{fragile}处")
        if ev.peak_area_mm2 < base.peak_area_mm2 * 0.80:
            pct = round((1.0 - ev.peak_area_mm2 / b_peak) * 100)
            tags.append(f"峰值截面积-{pct}%")
        if ev.max_area_jump_mm2 < base.max_area_jump_mm2 * 0.70:
            pct = round((1.0 - ev.max_area_jump_mm2 / b_jump) * 100)
            tags.append(f"面积突变-{pct}%")
        if ev.island_count < base.island_count:
            tags.append(f"孤岛{base.island_count}->{ev.island_count}")
        if ev.suction_cup_layers > 0:
            tags.append(f"吸盘风险({ev.suction_cup_layers}层)")
        ev.notes = "，".join(tags) if tags else ("原始姿态基准" if ev.is_original else "均衡姿态")

    ranked = sorted(evals, key=lambda e: e.composite_score)
    recommendations = [asdict(e) for e in ranked[:top_k]]
    extra = {}
    if spherical:
        metrics = {id(ev): pair for ev,pair in zip(evals,seating)}
        rows = [dict(asdict(ev), rank=i+1, inverted=ev.tilt_from_z_deg>90,
                     smooth_base_fraction=metrics[id(ev)][0], fragile_islands=metrics[id(ev)][1])
                for i,ev in enumerate(ranked)]
        inverted = [e for e in rows if e["inverted"]]
        chosen = next(e for e in rows if allow_invert or e["tilt_from_z_deg"] <= 70.)
        # Keep the global ordering separate from the actual auto-placement choice.
        # First slot is safe to execute. Reserve room for the best inverted
        # alternative without changing the caller's top_k contract.
        recommendations = [chosen]
        if top_k>=2 and inverted and not chosen["inverted"]:
            recommendations.append(inverted[0])
        recommendations.extend(row for row in rows if row not in recommendations)
        recommendations = recommendations[:top_k]
        recommendations.sort(key=lambda r:(r is not chosen,r["rank"]))
        extra = dict(selected=chosen, allow_invert=allow_invert,
                     inverted_recommendations=inverted, ranked_recommendations=rows)
    t_end = time.time()

    return {
        "triangles": int(len(triangles)),
        "candidates_screened": len(cands),
        "candidates_refined": len(evals),
        "front_axis": front_axis or "none",
        "baseline_original": asdict(base),
        "top_recommendations": recommendations,
        **extra,
        "timing_sec": {
            "coarse_screen": round(t_coarse - t0, 2),
            "exact_slice_refine": round(t_end - t_coarse, 2),
            "total": round(t_end - t0, 2),
        },
    }
