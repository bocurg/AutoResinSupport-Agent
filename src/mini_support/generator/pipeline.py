"""Deterministic physics + master-craft miniature support generator (DEC-001 v0.6).

Upgrades over v0.2:
1. Exact 0.03 mm print-layer island precision: combines finer 0.06/0.08 mm bulk slicing
   with continuous-geometry Morse mesh local-minima detection verified at ``print_layer_mm``.
2. Zero-silent-drop island policy: multi-point retry + model-to-model mini-support bridge
   rescue (native CHITUBOX sub=3 tapered frustum) + mandatory post-routing Island Audit.
3. Planar non-crossing Warren truss bracing: eliminates XY edge crossings and pillar
   interferences, caps tall-model density (~3-5 braces/pillar) for clean wash & removal.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import Counter
from . import adaptive, bridge_planner as bridges, local_repair
from .bridge_planner import BentBridge
from .contact_proof import seat_area, first_layer_parent
from .config import V074Config, V075Config
from . import relay
from .birth_ring import BIRTH_LAYERS, edge_windows, blade_windows, blade_shape, blade_ridge, blade_seam
from .structure import standoff_bend_angle_deg, foundation_clear
from .plate import BuildPlateContext
from .apex_contact import ApexEvidence, ApexSite, eligible as apex_eligible, safe_apex_cap
from .birth_footprint import (BirthPatch, FootprintEvidence, eligible as inboard_eligible,
                              excluded_role as inboard_exclusion)
from .mesh_ops import cone_clear, cone_clearance, max_cap_penetration_mm
from .structure import (Member, SupportIndex, arm_audit, arm_valid, bridge_member, members,
                        pillar_clusters, free_spans, third_pillar, support_interferences, interference)
from .self_carrying import evaluate_self_carrying, host_veto
from .coverage_audit import FrontAudit, RetryGrid, branch_window, lineages
from .surface_classifier import classify_surfaces, contact_reason, contact_visibility
import math
import time
from typing import Any

from scipy.spatial import ConvexHull, QhullError, cKDTree
import numpy as np

from ..formats.chitubox_writer import BraceSpec, NewSupportSpec, SupportPath
from .config import SupportTierConfig, TIER_CONFIGS
from .mesh_ops import ComponentSliceInfo, TriangleSoupEngine


@dataclass
class IslandRecord:
    island_id: int
    point: np.ndarray
    normal: np.ndarray
    z: float
    area_mm2: float
    source: str                           # "raster" | "mesh_minima"
    layer_idx: int
    comp_key: tuple[int, int] | None
    bbox_xy: tuple[float, float, float, float]


@dataclass
class SupportCandidate:
    point: np.ndarray
    normal: np.ndarray
    role: str                             # "island" | "thin_edge" | "overhang" | "stability"
    eff_thick: float | None = None
    birth_area_mm2: float | None = None
    area_growth_15: float | None = None
    tip_diam: float = 0.22
    pillar_diam: float = 0.90
    knee_xyz: tuple[float, float, float] | None = None
    route_status: str = "pending"         # "direct" | "elbow" | "mini_bridge" | "blocked_skipped"
    layer_idx: int = 0
    comp_key: tuple[int, int] | None = None
    island_id: int | None = None
    penetration_mm: float = 0.05
    rod: bool = False
    surface: str = "VISIBLE"
    inset: float = math.inf
    spec: NewSupportSpec | None = None
    bridge: BraceSpec | None = None
    birth_origin: tuple[float, float, float] | None = None
    birth_z: float | None = None
    rescue_depth_limit: float | None = None
    critical: bool = False
    bridge_verified: bool = False
    cluster_anchor: bool = False
    terminal_tilt: bool = False
    terminal_birth: bool = False
    critical_birth: bool = False
    load_critical: bool = False
    wrist: bool = False
    locked: bool = False
    bridge_normal: tuple | None = None
    exposed_front: bool = False
    front_end: bool = False
    protection_reason: str = ""
    plate_area: float = 0.
    micro: bool = False
    footprint: FootprintEvidence | None = None
    apex: ApexEvidence | None = None


def _visible_exception(c):
    if c.surface == "VISIBLE":
        if c.rod:
            return "rod"
        if c.role == "island" and c.critical:
            return "critical_island"
    return None


def heavy_site(c):
    return (c.surface in ("SOLE", "MATING", "HIDDEN") and math.isfinite(c.inset)
            and c.inset >= .30 and c.normal[2] <= -.65
            and c.eff_thick is not None and c.eff_thick >= 1.5 and not c.rod)


def _contact_cfg(c, cfg):
    if cfg.enable_branch_reinforcement and c.load_critical:
        # Keep the writer's overlap and float32 tolerance inside the length limit.
        return replace(cfg, visible_max_cap_depth_mm=cfg.load_cap_mm,
                       tip_target_length_mm=cfg.load_tip_length,
                       tip_min_length_mm=cfg.load_tip_length,
                       tip_max_length_mm=cfg.load_tip_length+.001)
    if cfg.adaptive and c.surface == "VISIBLE" and (c.critical_birth or c.load_critical):
        return replace(cfg, visible_max_cap_depth_mm=adaptive.policy(c, cfg)[2])
    return cfg


def _limit_tip(c, diameter, cfg):
    if cfg.adaptive and c.surface == "VISIBLE" and (c.critical_birth or c.load_critical):
        return min(diameter, adaptive.policy(c, cfg)[0])
    if c.role == "blade_seam":
        return cfg.thin_edge_tip_diam
    if cfg.visible_max_cap_depth_mm is not None and c.surface == "VISIBLE" and not c.rod:
        return cfg.secondary_diam if c.wrist and c.role == "island" else min(diameter, cfg.visible_max_tip_diam)
    if c.role == "blade_birth":
        return min(cfg.blade_aux_tip_diam, cfg.blade_aux_tip_max_diam, .20)
    if c.rod:
        return cfg.rod_diam
    if c.cluster_anchor:
        return min(diameter, cfg.visible_max_tip_diam)
    if c.surface == "VISIBLE":
        return min(diameter, cfg.secondary_diam if _visible_exception(c) else cfg.visible_max_tip_diam)
    return diameter


def _upper_radius(c, cfg, segmented=False):
    if cfg.enable_branch_reinforcement and c.load_critical:
        return cfg.load_neck_diam/2
    upper = cfg.tip_upper_diam_mm
    if (not segmented and c.surface == "VISIBLE" and not _visible_exception(c)
            and cfg.visible_straight_upper_diam_mm is not None):
        upper = cfg.visible_straight_upper_diam_mm
    return min(c.pillar_diam/2, max(c.tip_diam*.7, upper/2))


def _root_gap(point, diameter, other):
    gap = math.dist(point, other.point) - (diameter + other.tip_diam)/2
    if other.bridge:
        radius = other.bridge.radius2 or other.bridge.radius
        gap = min(gap, math.dist(point, other.bridge.p2) - diameter/2 - radius)
    return gap


def _retry_depths(c, cfg):
    yield c.penetration_mm
    if (c.role == "island" and cfg.enable_shallow_birth_retry
            and not (c.surface == "VISIBLE" and cfg.visible_depth_override is not None)):
        for depth in (.030, .020):
            if depth < c.penetration_mm:
                yield depth


def _downsample_downward_candidates(
    engine: TriangleSoupEngine,
    nz_threshold: float,
    voxel_mm: float = 0.35,
    *, with_faces=False,
) -> tuple:
    """Select one representative downward-facing surface point per spatial voxel."""
    mask = (engine.tri_normals[:, 2] <= nz_threshold) & (engine.tri_areas > 1e-6)
    ids = np.nonzero(mask)[0]
    if len(ids) == 0:
        empty = np.empty((0, 3)), np.empty((0, 3))
        return (*empty, ids) if with_faces else empty
    pts = engine.tri_centroids[ids]
    nrms = engine.tri_normals[ids]
    # Include interiors of coarse STL facets regardless of tessellation density.
    extra, normals, face_ids = [], [], []
    for i in ids[engine.tri_areas[ids] > .5]:
        count = min(160,int(math.ceil(max(np.linalg.norm(engine.e1[i]),
                                          np.linalg.norm(engine.e2[i]))/.5)))
        a,b = np.tril_indices(count)
        q = engine.v0[i]+((a-b+.33)[:,None]*engine.e1[i]+(b+.33)[:,None]*engine.e2[i])/count
        extra.append(q)
        face_ids.append(np.full(len(q), i, dtype=ids.dtype))
        normals.append(np.broadcast_to(engine.tri_normals[i],q.shape))
    if extra:
        ids = np.concatenate([ids, *face_ids])
        pts = np.concatenate([pts,*extra])
        nrms = np.concatenate([nrms,*normals])

    q = np.floor((pts - engine.bbox_min) / voxel_mm).astype(np.int64)
    order = np.lexsort((pts[:, 2], q[:, 2], q[:, 1], q[:, 0]))
    q_s = q[order]
    pts_s = pts[order]
    nrms_s = nrms[order]
    if len(q_s) == 1:
        return (pts_s, nrms_s, ids[order]) if with_faces else (pts_s, nrms_s)
    changed = np.any(q_s[1:] != q_s[:-1], axis=1)
    first_idx = np.concatenate(([0], np.nonzero(changed)[0] + 1))
    selected = pts_s[first_idx], nrms_s[first_idx]
    return (*selected, ids[order[first_idx]]) if with_faces else selected


def _point_to_component_key(
    pt: np.ndarray, stack: dict[str, Any]
) -> tuple[int, tuple[int, int] | None]:
    zs = stack["zs"]
    if len(zs) == 0:
        return 0, None
    li = int(np.clip(np.searchsorted(zs, float(pt[2])), 0, len(zs) - 1))
    ix = int(np.clip(math.floor((pt[0] - stack["origin_xy"][0]) / stack["pixel_mm"]), 0, stack["nx"] - 1))
    iy = int(np.clip(math.floor((pt[1] - stack["origin_xy"][1]) / stack["pixel_mm"]), 0, stack["ny"] - 1))
    for dl in (0, 1, -1, 2):
        l_try = li + dl
        if not (0 <= l_try < len(zs)):
            continue
        lbl_img = stack["layer_labels"][l_try]
        val = int(lbl_img[iy, ix])
        if val > 0:
            return l_try, (l_try, val)
        y0, y1 = max(0, iy - 2), min(stack["ny"], iy + 3)
        x0, x1 = max(0, ix - 2), min(stack["nx"], ix + 3)
        patch = lbl_img[y0:y1, x0:x1]
        nz = patch[patch > 0]
        if len(nz) > 0:
            return l_try, (l_try, int(nz[0]))
    return li, None


def _build_descendant_area_at_dz(
    stack: dict[str, Any], start_key: tuple[int, int] | None, dz_mm: float = 1.5
) -> float | None:
    if start_key is None:
        return None
    comps: dict[tuple[int, int], ComponentSliceInfo] = stack["components"]
    if start_key not in comps:
        return None
    children: dict[tuple[int, int], list[tuple[int, int]]] = stack.get("_children")
    if children is None:
        children = {}
        for ck, info in comps.items():
            for pk in info.parent_keys:
                children.setdefault(pk, []).append(ck)
        stack["_children"] = children

    steps = max(1, int(round(dz_mm / stack["dz_mm"])))
    target_layer = min(len(stack["zs"]) - 1, start_key[0] + steps)
    frontier = {start_key}
    cur_layer = start_key[0]
    if comps[start_key].parent_keys:
        return None
    peak = comps[start_key].area_mm2
    while cur_layer < target_layer and frontier:
        nxt: set[tuple[int, int]] = set()
        for k in frontier:
            for ch in children.get(k, ()):
                if set(comps[ch].parent_keys) <= frontier:
                    nxt.add(ch)
        if not nxt:
            break
        frontier = nxt
        cur_layer += 1
        peak = max(peak, sum(comps[k].area_mm2 for k in frontier))
    return peak


def _grade_support(
    cand: SupportCandidate,
    cfg: SupportTierConfig,
    z_min: float,
) -> tuple[float, float]:
    """Assign (tip_diam, pillar_diam) calibrated from Task 2 + Print Test #1.

    Key Print Test #1 fixes:
    - Restrict heavy anchors strictly to true bottom hidden zones (NEVER mid-body texture bumps).
    - Enforce ``island_min_tip_diam`` on genuine hanging island births (prevents hammer-handle snap).
    """
    z_rel = float(cand.point[2] - z_min)
    nz = float(cand.normal[2])
    thick = cand.eff_thick
    a15 = cand.area_growth_15 or 0.0
    birth_a = cand.birth_area_mm2 or 0.0

    is_bottom_heavy = (
        (cand.role in ("island", "stability") and z_rel <= 2.8 and nz <= -0.70 and (thick is None or thick >= 1.8))
        or (cand.role == "island" and z_rel <= 7.5 and birth_a >= 0.40 and a15 >= 8.0 and (thick is None or thick >= 2.0))
        or (z_rel <= 1.0 and nz <= -0.78 and (thick is None or thick >= 1.4))
    )
    if cand.rod:
        cand.penetration_mm = cfg.rod_depth
        return cfg.rod_diam, cfg.body_pillar_diam
    if is_bottom_heavy:
        cand.penetration_mm = cfg.heavy_depth
        return cfg.heavy_tip_diam, cfg.heavy_pillar_diam

    if cand.role == "island" and a15 >= 6.0:
        cand.penetration_mm = cfg.secondary_depth
        return cfg.secondary_diam, cfg.body_pillar_diam
    if thick is not None and thick <= 0.60:
        tip_d, pil_d = cfg.thin_edge_tip_diam, cfg.thin_edge_pillar_diam
    elif thick is not None and thick <= 2.00:
        tip_d, pil_d = cfg.slender_tip_diam, cfg.slender_pillar_diam
    else:
        tip_d, pil_d = cfg.body_tip_diam, cfg.body_pillar_diam

    # Hanging island births (hammer handles, weapons, chins, fingers) need reliable peel anchor floor!
    if cand.role == "island" and tip_d < cfg.island_min_tip_diam:
        tip_d = cfg.island_min_tip_diam
        pil_d = max(pil_d, cfg.slender_pillar_diam)
    cand.penetration_mm = cfg.edge_depth if tip_d < 0.22 else cfg.body_depth
    return tip_d, pil_d


def _voxel_thickness_estimate(
    pts: np.ndarray, stack: dict[str, Any], max_mm: float = 10.0
) -> np.ndarray:
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    solid = stack["solid_3d"]
    nz, ny, nx = solid.shape
    dz = stack["dz_mm"]
    px = stack["pixel_mm"]
    ox, oy = stack["origin_xy"]
    zs = stack["zs"]

    ix = np.clip(np.floor((pts[:, 0] - ox) / px).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((pts[:, 1] - oy) / px).astype(np.int32), 0, ny - 1)
    iz = np.clip(np.searchsorted(zs, pts[:, 2]).astype(np.int32), 0, nz - 1)

    max_steps = min(nz, int(math.ceil(max_mm / dz)) + 1)
    out = np.full(len(pts), None, dtype=object)
    for i in range(len(pts)):
        x0, y0, z0 = int(ix[i]), int(iy[i]), int(iz[i])
        col = solid[z0 : min(nz, z0 + max_steps), y0, x0]
        ones = np.nonzero(col)[0]
        if len(ones) == 0:
            continue
        start = int(ones[0])
        if start > 2:
            continue
        after = col[start:]
        zeros = np.nonzero(~after)[0]
        run = int(zeros[0]) if len(zeros) > 0 else len(after)
        out[i] = max(dz, run * dz)
    return out


def _point_clear_in_volume(
    pt: np.ndarray, stack: dict[str, Any], vol_key: str = "solid_3d"
) -> bool:
    zs = stack["zs"]
    if len(zs) == 0:
        return True
    z = float(pt[2])
    if z < float(zs[0]) or z > float(zs[-1]):
        return True
    iz = min(int(zs.searchsorted(z)), len(zs) - 1)
    ix = int(math.floor((pt[0] - stack["origin_xy"][0]) / stack["pixel_mm"]))
    iy = int(math.floor((pt[1] - stack["origin_xy"][1]) / stack["pixel_mm"]))
    if ix < 0 or ix >= stack["nx"] or iy < 0 or iy >= stack["ny"]:
        return True
    return not bool(stack[vol_key][iz, iy, ix])


def _column_clear_in_volume(
    x: float, y: float, z_top: float, stack: dict[str, Any], z_headroom_mm: float = 0.65
) -> bool:
    zs = stack["zs"]
    if len(zs) == 0 or (z_top + z_headroom_mm) < float(zs[0]):
        return True
    ix = int(math.floor((x - stack["origin_xy"][0]) / stack["pixel_mm"]))
    iy = int(math.floor((y - stack["origin_xy"][1]) / stack["pixel_mm"]))
    if ix < 0 or ix >= stack["nx"] or iy < 0 or iy >= stack["ny"]:
        return True
    iz = min(int(zs.searchsorted(z_top + z_headroom_mm)), len(zs) - 1)
    return not bool(stack["blocked_below"][iz, iy, ix])


def _segment_clear_in_volume(
    p0: np.ndarray,
    p1: np.ndarray,
    stack: dict[str, Any],
    *,
    steps: int = 12,
    start_step: int = 3,
    vol_key: str = "solid_3d",
) -> bool:
    for s in range(start_step, steps + 1):
        t = s / steps
        pt = p0 + (p1 - p0) * t
        if not _point_clear_in_volume(pt, stack, vol_key=vol_key):
            return False
    return True


def _rescue_axes(n, radius, depth, cfg):
    """Bound departure analytically before generating any elbow paths."""
    if radius>.08 or not 0.<depth<=.012:
        return
    spare = cfg.visible_max_cap_depth_mm - 3e-6 - depth
    if spare <= 0:
        return
    tilt = min(math.radians(cfg.visible_max_departure_deg),math.asin(min(1.,spare/radius)))
    tangent = np.cross(n,np.eye(3)[np.argmin(abs(n))])
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(n,tangent)
    for angle in (tilt,.65*tilt):
        for t in np.arange(8)*math.pi/4:
            d = n*math.cos(angle)+(math.cos(t)*tangent+math.sin(t)*bitangent)*math.sin(angle)
            if d[2]<=-.14:
                yield d


def _cap_reject_key(a, end, normal, cfg):
    if not isinstance(cfg,V074Config):
        return "cap_depth"
    axis = np.subtract(end,a)
    if axis@normal < math.cos(math.radians(cfg.visible_max_departure_deg))*np.linalg.norm(axis):
        return "departure_angle"
    return "cap_penetration"


def _cap_ok(a, end, radius, depth, normal, cfg):
    if cfg.visible_max_cap_depth_mm is None:
        return True
    axis = np.subtract(end, a)
    if axis @ normal < math.cos(math.radians(cfg.visible_max_departure_deg))*np.linalg.norm(axis):
        return False
    return max_cap_penetration_mm(radius, depth, axis, normal) <= cfg.visible_max_cap_depth_mm - 2e-6


def _checked_path(engine, sp, normal, cfg, visible, *, rejects=None):
    if not cfg.enable_tiered_clearance and cfg.visible_max_cap_depth_mm is None:
        return _path_clear(engine, sp, normal)
    if cfg.enable_plate_geometry and not foundation_clear(engine, sp):
        if rejects is not None:
            rejects["column"] += 1
        return False
    if rejects is not None:
        return _path_clear(engine, sp, normal, cfg, visible, rejects=rejects)
    return _path_clear(engine, sp, normal, cfg, visible)


def _path_clear(engine, sp, normal=None, cfg=None, visible=True, *, rejects=None):
    path = SupportPath.resolve(sp)
    a, end = np.array(sp.contact_xyz), np.array(path.tip_end)
    if cfg is not None:
        if not arm_valid(sp, cfg):
            return False
        if visible and normal is not None and not _cap_ok(
                a, end, sp.tip_radius, sp.penetration_mm or 0., normal, cfg):
            if rejects is not None:
                reason = _cap_reject_key(a,end,normal,cfg)
                rejects[reason] = rejects.get(reason,0)+1
            return False
        if cfg.enable_tiered_clearance:
            gap = max(cfg.tip_min_hard_clearance_mm, cfg.tip_safe_clearance_mm)
            contact = None if normal is None else (a+normal*(sp.penetration_mm or 0), normal)
            if not cone_clear(engine, a, end, sp.tip_radius, path.neck, gap, contact, rejects=rejects):
                return False
            k = np.asarray(sp.knee_xyz)
            arm = cfg.arm_safe_clearance_mm
            if path.arm_start and not engine.envelope_clear(path.arm_start, k, path.neck+arm,
                                                            sp.tip_upper_radius+arm):
                if rejects is not None:
                    rejects["arm"] += 1
                return False
            knot = sp.pillar_radius*1.04 + arm
            clear = (engine.envelope_clear(k, k, knot, knot, sphere=True)
                    and engine.envelope_clear(k, np.array([*k[:2], sp.base_z+1]),
                                              sp.pillar_radius+arm, sp.pillar_radius+arm))
            if rejects is not None and not clear:
                rejects["column"] += 1
            return clear
    # Check smallest local bounding boxes FIRST (tip -> arm -> knee sphere -> tall vertical pillar last!).
    trim = min(.24, path.length*.35)/path.length
    if not engine.envelope_clear(a+(end-a)*trim,end,
            sp.tip_radius+(path.neck-sp.tip_radius)*trim+.025,path.neck+.07):
        return False
    if normal is not None and not engine.envelope_clear(a,a+(end-a)*trim,sp.tip_radius,
            sp.tip_radius+(path.neck-sp.tip_radius)*trim,
            contact=(a+normal*(sp.penetration_mm or 0),normal)):
        return False
    k = np.array(sp.knee_xyz)
    if path.arm_start is not None and not engine.envelope_clear(
            path.arm_start,k,path.neck+.09,sp.tip_upper_radius+.09):
        return False
    knot = sp.pillar_radius*1.04
    if not engine.envelope_clear(k,k,knot,knot,sphere=True):
        return False
    return engine.envelope_clear(k, np.array([*k[:2], sp.base_z+1]),
                                 sp.pillar_radius+.14,sp.pillar_radius+.14)


def _neck(tip, upper, load=False):
    if load:
        return upper
    return min(upper, max(.38 if tip >= .17 else .32, tip+.05))


def _route_one_elbow(
    engine: TriangleSoupEngine,
    stack: dict[str, Any],
    contact: np.ndarray,
    normal: np.ndarray,
    plate_z: float,
    tip_length: float,
    pillar_radius: float,
    model_center_xy: np.ndarray,
    *,
    tip_radius: float = 0.11,
    tip_upper_radius: float = 0.31,
    straight_upper_radius: float | None = None,
    min_departure_dot: float = 0.45,
    wide_search: bool = False,
    tip_mode: str = "single",
    penetration: float = 0.0,
    rejects: dict[str, int] | None = None,
    cfg=None,
    index=None,
    guard=False,
    preserve_ring=False,
    essential=True,
    refine=False,
    visible=True,
    load=False,
    micro=False,
    cap_guard=None,
    exit_axes=None,
):
    """Return knee, routing status and optional standoff."""
    def reject(key):
        if rejects is not None:
            rejects[key] = rejects.get(key, 0) + 1

    cx, cy, cz = float(contact[0]), float(contact[1]), float(contact[2])
    base_top_z = plate_z + 1.0
    knot_headroom = pillar_radius * 1.25

    n_vec = np.asarray(normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n_vec))
    n_unit = n_vec / n_len if n_len > 1e-6 else np.array([0.0, 0.0, -1.0])

    n_xy = np.array([n_unit[0], n_unit[1]], dtype=np.float64)
    rad_xy = np.array([cx - model_center_xy[0], cy - model_center_xy[1]], dtype=np.float64)
    if np.linalg.norm(n_xy) > 0.15:
        pref_xy = n_xy / np.linalg.norm(n_xy)
    elif np.linalg.norm(rad_xy) > 0.15:
        pref_xy = rad_xy / np.linalg.norm(rad_xy)
    else:
        pref_xy = np.array([1.0, 0.0], dtype=np.float64)

    # Closest unit direction to the normal satisfying the mandatory Z drop.
    cfg = cfg or TIER_CONFIGS["thin"]
    detail = rejects if cfg.enable_micro_rescue else None
    if detail is not None:
        for key in ("cap_depth", "backface", "root_cone", "distal_cone",
                    "bend", "arm", "column", "support_conflict"):
            detail.setdefault(key,0)
    limit = min(2.2,cfg.tip_max_length_mm)
    entered = contact - penetration*n_unit
    direction = n_unit.copy()
    slope = .14 if cfg.enable_tiered_clearance else .30
    if direction[2] > -slope:
        direction = np.r_[pref_xy * math.sqrt(1-slope*slope), -slope]

    # Pre-check the fixed dogleg tip segments ONCE per contact (instead of 1,000+ times per knee!).
    neck_r = _neck(tip_radius, tip_upper_radius, load)
    dogleg_bends: list[tuple[np.ndarray, tuple[float, float, float]]] = []
    if tip_mode == "selective_dogleg":
        sizes = dict.fromkeys((cfg.tip_target_length_mm, cfg.tip_min_length_mm if micro or (isinstance(cfg,V074Config) and cfg.epic)
                               else max(1., cfg.tip_min_length_mm)))
        axes = (direction,) if exit_axes is None else exit_axes
        for size, axis in ((s,d) for d in axes for s in sizes):
            if micro and axis[2] > -.14:
                continue
            b = entered + (min(size, limit - .001) - .08) * axis
            if not _segment_clear_in_volume(entered, b, stack, steps=4, start_step=2, vol_key="solid_3d"):
                if detail is not None:
                    reject("distal_cone")
                continue
            tip_end = b + 0.08 * axis
            if cfg.enable_tiered_clearance:
                if visible and not _cap_ok(entered, tip_end, tip_radius, penetration, n_unit, cfg):
                    if detail is not None:
                        reject(_cap_reject_key(entered,tip_end,n_unit,cfg))
                    continue
                gap = max(cfg.tip_min_hard_clearance_mm, cfg.tip_safe_clearance_mm)
                if cone_clear(engine, entered, tip_end, tip_radius, neck_r, gap, (contact, n_unit),
                              rejects=detail):
                    dogleg_bends.append((b, tuple(b)))
                    if (micro or (isinstance(cfg,V074Config) and cfg.visible_max_departure_deg>10)) and len(dogleg_bends) >= 4:
                        if index is None or sum(not index.conflicts([Member(entered, x[0], tip_radius, neck_r)]) for x in dogleg_bends) >= 2:
                            break
                continue
            t_len = float(np.linalg.norm(tip_end - entered))
            trim = min(.24, t_len * .35) / max(t_len, 1e-9)
            if not engine.envelope_clear(
                entered + (tip_end - entered) * trim, tip_end,
                tip_radius + (neck_r - tip_radius) * trim + .025, neck_r + .07,
            ):
                continue
            if not engine.envelope_clear(
                entered, entered + (tip_end - entered) * trim,
                tip_radius, tip_radius + (neck_r - tip_radius) * trim,
                contact=(contact, n_unit),
            ):
                continue
            dogleg_bends.append((b, tuple(b)))
        # If every straight-normal first segment collides with an already-placed support,
        # fan gently within the standard departure limit to sidestep the neighbor pillar.
        if (isinstance(cfg, V074Config) and essential and exit_axes is None
                and index is not None and cfg.enable_tiered_clearance and dogleg_bends
                and all(index.conflicts([Member(entered, x[0], tip_radius, neck_r)]) for x in dogleg_bends)):
            t1 = np.cross(n_unit, np.eye(3)[int(np.argmin(np.abs(n_unit)))])
            t1 /= max(float(np.linalg.norm(t1)), 1e-9)
            t2 = np.cross(n_unit, t1)
            gap = max(cfg.tip_min_hard_clearance_mm, cfg.tip_safe_clearance_mm)
            added = 0
            for tilt_deg in (6.0, 9.0):
                if tilt_deg > cfg.visible_max_departure_deg - 0.1:
                    continue
                rad = math.radians(tilt_deg)
                for k in range(12):
                    phi = k * (math.pi / 6.0)
                    ax = math.cos(rad) * n_unit + math.sin(rad) * (math.cos(phi) * t1 + math.sin(phi) * t2)
                    if ax[2] > -slope:
                        continue
                    for size in sizes:
                        b = entered + (min(size, limit - .001) - .08) * ax
                        tip_end = b + 0.08 * ax
                        if index.conflicts([Member(entered, tip_end, tip_radius, neck_r)]):
                            continue
                        if visible and not _cap_ok(entered, tip_end, tip_radius, penetration, n_unit, cfg):
                            continue
                        if not _segment_clear_in_volume(entered, b, stack, steps=4, start_step=2, vol_key="solid_3d"):
                            continue
                        if cone_clear(engine, entered, tip_end, tip_radius, neck_r, gap, (contact, n_unit)):
                            dogleg_bends.insert(added, (b, tuple(b)))
                            added += 1
                            break
                    if added >= 4:
                        break
                if added >= 4:
                    break

    fallback = None
    best_rank = -1
    extra_checks = 0

    def attempt(knee, low, high, status):
        nonlocal fallback, best_rank, extra_checks
        vec = knee-entered
        length = np.linalg.norm(vec)
        dot = float(vec@n_unit/length)
        bypass = micro and dogleg_bends and tip_mode == "selective_dogleg" and high > 1
        if not low <= dot < high and not bypass:
            reject("reject_dot")
            return None
        if (visible and cfg.visible_max_cap_depth_mm is not None
                and not dogleg_bends and dot < math.cos(math.radians(cfg.visible_max_departure_deg))):
            if detail is not None:
                reject("departure_angle" if isinstance(cfg,V074Config) else "cap_depth")
            return None
        if knee[2] < base_top_z+.15 or not _column_clear_in_volume(
                *knee,stack,z_headroom_mm=knot_headroom):
            reject("reject_column")
            if detail is not None:
                reject("column")
            return None
        choices = []
        coaxial = not visible or _cap_ok(entered, knee, tip_radius, penetration, n_unit, cfg)
        if detail is not None and not coaxial and not dogleg_bends:
            reject(_cap_reject_key(entered,knee,n_unit,cfg))
        if tip_mode == "selective_dogleg" and (dot < math.cos(math.radians(10)) or
                (cfg.enable_tiered_clearance and (not coaxial or length > limit))):
            for b, b_tup in dogleg_bends:
                leg = knee-b
                if -leg[2] >= .25 and (cfg.enable_arm_limits or -leg[2] >= np.linalg.norm(leg[:2])):
                    choices.append((b_tup, True))
        if (dot >= .7 or tip_mode == "single") and coaxial and low <= dot < high:
            if length > limit-1e-5:
                size = cfg.tip_target_length_mm if cfg.enable_rigid_short_tip else limit-.001
                choices.append((tuple(entered+vec*((min(size,limit-.001)-.08)/length)), False))
            elif length >= cfg.tip_min_length_mm:
                choices.append((None, False))
        for bend, prechecked_tip in choices:
            upper = tip_upper_radius if bend or straight_upper_radius is None else straight_upper_radius
            sp = NewSupportSpec(tuple(entered), tip_radius, upper, pillar_radius,
                base_z=plate_z, knee_xyz=tuple(knee), standoff_xyz=bend,
                standoff_radius=neck_r if bend else None,
                max_sub1_length_mm=limit, penetration_mm=penetration)
            if cfg.enable_plate_geometry:
                sp = replace(sp, base_bot_radius=cfg.base_bot_radius_mm, base_top_radius=pillar_radius)
            if not arm_valid(sp, cfg, rejects):
                if detail is not None:
                    reject("bend" if standoff_bend_angle_deg(entered,bend,knee) > cfg.standoff_max_bend_deg else "arm")
                continue
            if cap_guard is not None and not cap_guard(SupportPath.resolve(sp)):
                reject("backface")
                continue
            if bend is not None:
                b_arr = np.asarray(bend)
                if not prechecked_tip and not _segment_clear_in_volume(entered, b_arr, stack, steps=4, start_step=2):
                    if detail is not None:
                        reject("distal_cone")
                    continue
                if not _segment_clear_in_volume(b_arr, knee, stack, steps=7, start_step=1):
                    if detail is not None:
                        reject("arm")
                    continue
            elif not _segment_clear_in_volume(entered, knee, stack, steps=5, start_step=2):
                if detail is not None:
                    reject("distal_cone")
                continue
            rank = 3
            gap = math.inf
            if index is not None:
                if cfg.enable_pillar_avoidance:
                    gap = index.gap(knee, pillar_radius, cfg.preferred_pillar_gap_mm)
                    rank = 3 if gap >= cfg.preferred_pillar_gap_mm else 2 if gap >= cfg.minimum_pillar_gap_mm else 1
                if (rank*4+3 if cfg.enable_tiered_clearance else rank) <= best_rank:
                    continue
                parts = members(sp)
                conflict = index.conflicts(parts)
                # A collision-free, full-length normal exit at a critical ring
                # outranks shortening its tip or reaching farther for extra gap.
                if (preserve_ring and not conflict and prechecked_tip and gap >= 0
                        and math.dist(entered, bend) >= cfg.tip_target_length_mm - .081
                        and math.dist(bend, knee) + .05 <= cfg.arm_review_length_mm):
                    rank = 3
                if conflict:
                    if detail is not None:
                        reject("support_conflict")
                    if guard or (index.guards and index.conflicts(parts, guards_only=True)):
                        continue
                    # Allow a joint only inside a proven overlap; otherwise keep
                    # a last-resort route exclusively for mandatory birth anchors.
                    nearby = set().union(*(index.near(m) for m in parts))
                    def unsafe(i):
                        previous = index.parts[i]
                        other = previous[0]
                        welded = (i >= 0 and cfg.enable_structural_clusters
                                  and min(other.a[2], knee[2])-max(other.b[2], base_top_z)
                                  >= cfg.cluster_min_height_mm
                                  and math.dist(other.a[:2], knee[:2]) + cfg.cluster_min_overlap_mm
                                  <= (other.r+pillar_radius)*math.cos(math.pi/16))
                        return interference(parts, previous, welded) is not None
                    if any(unsafe(i) for i in nearby):
                        if not essential or cfg.enable_tiered_clearance:
                            continue
                        rank = 0
                    else:
                        rank = 1
                    if (rank*4+3 if cfg.enable_tiered_clearance else rank) <= best_rank:
                        continue
            if fallback:
                extra_checks += 1
            if _checked_path(engine, sp, n_unit, cfg, visible, **({"rejects": detail} if detail is not None else {})):
                if cfg.enable_tiered_clearance:
                    path = SupportPath.resolve(sp)
                    preferred = cone_clear(engine, entered, path.tip_end, tip_radius, path.neck,
                                           cfg.tip_preferred_clearance_mm)
                    mild = standoff_bend_angle_deg(entered, bend, knee) <= cfg.standoff_preferred_bend_deg
                    rank = rank*4 + 2*int(preferred) + int(mild)
                    if rank <= best_rank:
                        continue
                result = tuple(knee), status, bend
                if rank == (15 if cfg.enable_tiered_clearance else 3):
                    return result
                fallback, best_rank = result, rank
            if extra_checks >= 6 and best_rank > 0:
                return fallback
        reject("reject_tip")
        return None

    dz_step = min(cfg.route_search_max_dz_mm, tip_length, max(1.0, cz - base_top_z - 0.3))
    direct_knee = contact + np.array([*(pref_xy * min(.55,cfg.route_search_max_xy_mm)), -dz_step])
    base_ang = math.atan2(pref_xy[1], pref_xy[0])
    angle_offsets = [0.0, 0.32, -0.32, 0.65, -0.65, 1.05, -1.05, 1.50, -1.50, 2.0, -2.0, 2.55, -2.55, math.pi]
    radii = [1.0, 1.7, 2.5, 3.4, 4.5, 5.8, 7.5, 9.5] + ([11.5, 14.0] if wide_search else [])
    dz_opts = [
        min(tip_length, max(1.2, cz - base_top_z - 0.3)),
        min(4.2, max(1.6, cz - base_top_z - 0.3)),
        min(5.8, max(2.2, cz - base_top_z - 0.3)),
    ] + ([min(7.5, max(2.5, cz - base_top_z - 0.3))] if wide_search else [])

    if cfg.enable_tiered_clearance and visible and not dogleg_bends:
        # A coaxial route must point almost along the normal. Avoid scanning
        # the entire elbow grid for trapped births with no valid first leg.
        radii = [r for r in radii if any(
            (r*math.hypot(*n_unit[:2])-dz*n_unit[2])/math.hypot(r,dz) > .975 for dz in dz_opts)]
    if refine:
        # Only revisit unresolved anchor conflicts. Fill angular and radial gaps
        # without relaxing the search bounds, contact, clearance or arm limits.
        angle_offsets += [(a+b)/2 for a, b in zip(sorted(angle_offsets), sorted(angle_offsets)[1:])]
        radii = sorted(radii + [.75, 1.35, 2.1, 3., 4., 5.1, 6.4])
        dz_opts += [min(d, cz-base_top_z-.3) for d in (2.4, 3.2, 5., 6.6)
                    if cz-base_top_z-.3 >= 1.6]

    # Disjoint bands avoid retrying a failed high-dot route at each relaxation.
    floor = 0.28 if wide_search else min_departure_dot
    bands = {max(.70,min_departure_dot),min_departure_dot,floor}
    if tip_mode == "selective_dogleg":
        # Try a normal exit before accepting shallow engagement on a coaxial arm.
        bands.add(math.cos(math.radians(10)))
    # Conservative lower bound on XY after removing the longest possible tip.
    # A short exception can only apply if even this optimistic length is short.
    groups = [[], []]
    reach = min(limit, max(1., cfg.tip_target_length_mm)) if cfg.enable_rigid_short_tip else limit
    for rad in radii:
        for dz_s in dict.fromkeys(dz_opts):
            if (rad > cfg.route_search_max_xy_mm or dz_s > cfg.route_search_max_dz_mm
                    or rad / dz_s > (2.6 if wide_search else 1.85)):
                continue
            if cfg.enable_arm_limits:
                x_min = max(0., rad - reach - abs(penetration))
                if x_min > cfg.arm_max_xy_mm:
                    reject("reject_arm_xy")
                    continue
                shortest = math.hypot(rad, dz_s) - reach - abs(penetration)
                angle = (cfg.arm_short_min_elevation_deg if shortest <= cfg.arm_short_length_mm
                         else cfg.arm_min_elevation_deg)
                if shortest > 0 and dz_s + abs(penetration) < x_min * math.tan(math.radians(angle)):
                    reject("reject_arm_angle")
                    continue
            groups[int(cfg.enable_arm_limits and rad > cfg.arm_preferred_xy_mm)].append((rad, dz_s))
    for group_id, pairs in enumerate(groups):
        high = 1.01
        for low in sorted(bands, reverse=True):
            if group_id == 0:
                if (n_unit[2] < -.5 or cfg.enable_tiered_clearance) and cfg.enable_rigid_short_tip:
                    straight = entered + (direction if cfg.enable_tiered_clearance else n_unit)*min(tip_length,cfg.route_search_max_dz_mm)
                    if np.linalg.norm(straight[:2]-contact[:2]) <= cfg.route_search_max_xy_mm:
                        result = attempt(straight, low, high, "direct")
                        if result:
                            return result
                result = attempt(direct_knee, low, high, "direct")
                if result:
                    return result
            for rad, dz_s in pairs:
                for da in angle_offsets:
                    ang = base_ang + da
                    knee = contact + [rad * math.cos(ang), rad * math.sin(ang), -dz_s]
                    result = attempt(knee, low, high, "elbow")
                    if result:
                        return result
            high = low
        if fallback and best_rank > 0:
            return fallback

    return fallback or (None, "blocked_skipped", None)


def _bridge_members(b):
    if isinstance(b, BentBridge):
        return [Member(x.p1,x.p2,x.radius,x.radius2) for x in b.pieces]
    if b.kind == "mini_bridge" and np.linalg.norm(np.subtract(b.p1,b.p2)) < .6:
        return [Member(b.p1,b.p2,b.radius,b.radius2 or b.radius)]
    return [bridge_member(b)]


def _bridge_cones(bridge):
    if isinstance(bridge,BentBridge):
        return tuple((np.array(x.p1),np.array(x.p2),x.radius,x.radius2) for x in bridge.pieces[:2])
    if np.linalg.norm(np.subtract(bridge.p1,bridge.p2)) < .6:
        return tuple(bridges.end_views(bridge))[:1]
    # Match the native writer's two tapers and optional cylindrical middle.
    a, b = np.asarray(bridge.p1), np.asarray(bridge.p2)
    length = math.dist(a, b)
    delta = (b-a)*(.5 if length <= 2.4 else min(1.2/length, .35))
    radius = bridge.radius2 or bridge.radius
    mid = max(.25, bridge.radius*1.5, radius*1.5)
    return (a, a+delta, bridge.radius, mid), (b, b-delta, radius, mid)


def _route_mini_support_bridge(
    engine: TriangleSoupEngine,
    point: np.ndarray,
    normal: np.ndarray,
    tip_radius: float,
    penetration_mm: float = 0.035,
    cfg=None, candidate=None, stats=None,
) -> BraceSpec | None:
    """Rescue a deep-cavity island trapped above lower model geometry with a slender double-needle bridge."""
    n_vec = np.asarray(normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n_vec))
    n_unit = n_vec / n_len if n_len > 1e-6 else np.array([0.0, 0.0, -1.0])

    dirs = [np.array([0.0, 0.0, -1.0], dtype=np.float64)]
    for tilt_deg in (18.0, 32.0):
        st = math.sin(math.radians(tilt_deg))
        ct = -math.cos(math.radians(tilt_deg))
        for k in range(6):
            ang = k * (math.pi / 3.0) + (0.26 if tilt_deg > 25.0 else 0.0)
            dirs.append(np.array([st * math.cos(ang), st * math.sin(ang), ct], dtype=np.float64))

    if cfg and cfg.enable_tiered_clearance:
        if n_unit[2] < -.35:
            tangent = np.cross(n_unit, np.eye(3)[np.argmin(abs(n_unit))])
            tangent /= np.linalg.norm(tangent)
            dirs.insert(0, n_unit)
            # A small cone of directions can fit a second, slightly tilted cap.
            for phi in np.arange(8)*math.pi/4:
                side = tangent*math.cos(phi)+np.cross(n_unit, tangent)*math.sin(phi)
                d = n_unit*math.cos(.14)+side*math.sin(.14)
                if d[2] <= -.35:
                    dirs.append(d)
            if cfg.adaptive:
                for deg in (4,7,10):
                    theta = math.radians(deg)
                    for phi in np.arange(16)*math.pi/8:
                        side = tangent*math.cos(phi)+np.cross(n_unit,tangent)*math.sin(phi)
                        d = n_unit*math.cos(theta)+side*math.sin(theta)
                        if d[2] <= -.35:
                            dirs.append(d)
        # Keep both flat caps shallow, even on a hidden-to-visible bridge.
        penetration_mm = min(penetration_mm, cfg.visible_edge_depth)
        tip_radius = min(tip_radius, cfg.visible_max_tip_diam/2)
        routes = []
        for d in dirs:
            if d @ n_unit < .97:
                if stats is not None:
                    stats["direction"] += 1
                continue
            hit = engine.ray_hit_face(point, d, t_min=.01, max_dist=14.)
            if not hit or hit[0] < .75:
                if stats is not None:
                    stats["host_distance"] += 1
                continue
            bot, n_bot = point+d*hit[0], engine.tri_normals[hit[1]]
            a, b = point-n_unit*penetration_mm, bot-n_bot*penetration_mm
            bridge = BraceSpec(tuple(a), tuple(b), tip_radius, radius2=tip_radius, kind="mini_bridge")
            ends = _bridge_cones(bridge)
            gap = max(cfg.tip_min_hard_clearance_mm, cfg.tip_safe_clearance_mm)
            if not all(_cap_ok(p, end, r, penetration_mm, n, cfg)
                       and cone_clear(engine, p, end, r, mid, gap, (q, n))
                       for (p, end, r, mid), q, n in zip(ends, (point, bot), (n_unit, n_bot))):
                if stats is not None:
                    stats["cap_or_cone"] += 1
                continue
            if hit[0]+2*penetration_mm > 2.4 and math.dist(ends[0][1], ends[1][1]) > 1e-6:
                radius = ends[0][3]+cfg.arm_safe_clearance_mm
                if not engine.envelope_clear(ends[0][1], ends[1][1], radius, radius):
                    if stats is not None:
                        stats["body"] += 1
                    continue
            preferred = all(cone_clear(engine, *end, cfg.tip_preferred_clearance_mm) for end in ends)
            routes.append(((not preferred, hit[0]), bridge, n_bot))
        if not routes and cfg.adaptive and n_unit[2] < -.45:
            # Independent normal-aligned ends with a short overlapping spine.
            # Export ordinary frusta so writer and collision geometry agree.
            tip_radius = min(tip_radius,.08)
            gap = max(cfg.tip_min_hard_clearance_mm,cfg.tip_safe_clearance_mm)
            a = point-n_unit*penetration_mm
            for d in dirs[:14]:
                hit = engine.ray_hit_face(point,d,t_min=.01,max_dist=4.)
                if not hit or hit[0] < .95:
                    continue
                bot = point+d*hit[0]
                n_bot = engine.tri_normals[hit[1]]
                if n_bot[2] < .45:
                    continue
                b = bot-n_bot*penetration_mm
                for length in (.38,.52,.75):
                    u,v = a+length*n_unit,b+length*n_bot
                    span = math.dist(u,v)
                    if span < .12 or u[2]-v[2] < .55*span:
                        continue
                    axis = (v-u)/span
                    if min(axis@n_unit,-axis@n_bot) < math.cos(math.radians(cfg.standoff_max_bend_deg)):
                        continue
                    mid = .15
                    start,end = u-axis*.04,v+axis*.04
                    if not engine.envelope_clear(start,end,mid+gap,mid+gap):
                        continue
                    pieces = (BraceSpec(tuple(a),tuple(u),tip_radius,mid),
                              BraceSpec(tuple(b),tuple(v),tip_radius,mid),
                              BraceSpec(tuple(start),tuple(end),mid,mid))
                    bridge = BentBridge(tuple(a),tuple(b),tip_radius,tip_radius,"mini_bridge",pieces)
                    if all(_cap_ok(x,y,r,penetration_mm,n,cfg)
                           and cone_clear(engine,x,y,r,m,gap,(q,n))
                           for (x,y,r,m),q,n in zip(_bridge_cones(bridge),(point,bot),(n_unit,n_bot))):
                        routes.append(((False,hit[0]),bridge,n_bot))
                        break
                if routes:
                    break
            if stats is not None:
                stats["bent_found" if routes else "bent_rejected"] += 1
        if not routes:
            return None
        _, bridge, n_bot = min(routes, key=lambda row: row[0])
        if candidate is not None:
            candidate.bridge_normal = tuple(n_bot)
            candidate.penetration_mm = penetration_mm
            candidate.tip_diam = 2*tip_radius
        return bridge

    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for d in dirs:
        # Prevent grazing bridges sliding flat against the top surface.
        if float(np.dot(d, n_unit)) < 0.35:
            continue
        hit = engine.ray_hit_face(point, d, t_min=0.01, max_dist=14.0)
        if hit is None:
            continue
        hit_t, face = hit
        if hit_t < 0.65 or np.dot(-d, engine.tri_normals[face]) < 0.35:
            continue
        p_bot = point + d * hit_t
        mid_start = point + d * 0.22
        mid_end = point + d * (hit_t - 0.22)
        if not engine.segment_is_clear(mid_start, mid_end, radius=max(0.25, 1.5 * tip_radius) + 0.04, start_trim=0.0):
            continue
        if best is None or hit_t < best[0]:
            best = (hit_t, d, p_bot)

    if best is None:
        return None
    _, d, p_bot = best
    inward = -n_unit
    p_top_pen = point + inward * penetration_mm
    p_bot_pen = p_bot + d * penetration_mm
    # Double-ended fine needle tips (materialize_brace expands cleanly to 0.50 mm mid-shaft!).
    r_bot = max(tip_radius, 0.09)
    return BraceSpec(
        p1=(float(p_top_pen[0]), float(p_top_pen[1]), float(p_top_pen[2])),
        p2=(float(p_bot_pen[0]), float(p_bot_pen[1]), float(p_bot_pen[2])),
        radius=float(tip_radius),
        radius2=float(r_bot),
        kind="mini_bridge",
    )


def _segments_intersect_2d(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    """Return True if open 2D segments (a1, a2) and (b1, b2) properly cross or overlap."""
    # Quick AABB reject
    if (
        max(a1[0], a2[0]) < min(b1[0], b2[0]) - eps
        or max(b1[0], b2[0]) < min(a1[0], a2[0]) - eps
        or max(a1[1], a2[1]) < min(b1[1], b2[1]) - eps
        or max(b1[1], b2[1]) < min(a1[1], a2[1]) - eps
    ):
        return False

    def cross(o: tuple[float, float], p: tuple[float, float], q: tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = cross(a1, a2, b1)
    d2 = cross(a1, a2, b2)
    d3 = cross(b1, b2, a1)
    d4 = cross(b1, b2, a2)
    if max(abs(d1), abs(d2), abs(d3), abs(d4)) <= eps:
        axis = int(abs(a1[1]-a2[1]) > abs(a1[0]-a2[0]))
        lo = max(min(a1[axis], a2[axis]), min(b1[axis], b2[axis]))
        hi = min(max(a1[axis], a2[axis]), max(b1[axis], b2[axis]))
        return hi-lo > eps
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True
    return False


def _point_to_seg_dist_2d(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def _generate_truss_braces(specs, engine, stack, plate_z, cfg, *, owners=None, bridges=()):
    """Commit a wall only after a safe rod has been reserved in the output budget."""
    from scipy.spatial import cKDTree

    n = len(specs)
    parts = [members(sp, plate_z) for sp in specs]
    index = SupportIndex()
    for i, pieces in enumerate(parts):
        index.put(i, pieces)
    for i, b in enumerate(bridges, 1):
        index.put(-i, _bridge_members(b))
    groups, owner, graph, overlaps = pillar_clusters(parts, cfg)
    xy = [p[0].a[:2] for p in parts]
    top = [p[0].a[2] for p in parts]
    heights = [top[i] - p[0].b[2] for i, p in enumerate(parts)]
    ceiling = [min(top[i] - cfg.brace_breakoff_margin_mm,
                   sp.contact_xyz[2] - (sp.penetration_mm or 0) - cfg.brace_surface_margin_mm)
               for i, sp in enumerate(specs)]
    radius = cfg.brace_diam_mm / 2
    budget = math.ceil(cfg.brace_target_max_per_pillar * n)
    reject = Counter()
    edges, links, extras = [], [], []
    angles = [[] for _ in parts]
    connected = set()
    gap = cfg.minimum_pillar_gap_mm
    rod_index = SupportIndex()

    def crosses(i, j, previously):
        return any(i not in (u, v) and j not in (u, v)
                   and _segments_intersect_2d(xy[i], xy[j], xy[u], xy[v])
                   for u, v in previously)

    def conflict(i, j, rod):
        nearby = index.near(rod, gap)
        if third_pillar(rod, i, j, parts, graph, nearby, gap):
            return "third_pillar"
        for k in nearby:
            obstacles = index.parts[k] if k < 0 else parts[k][2:]
            if any(rod.hits(m, gap) for m in obstacles):
                return "support"
        # X-bays within one wall and joints on a common shaft are intentional.
        for k in rod_index.near(rod):
            u, v, other = links[k]
            if {i, j} == {u, v} or not rod.hits(other):
                continue
            if any(a == b and abs(p[2]-q[2]) <= 2*radius
                   for a, p in ((i, rod.a), (j, rod.b))
                   for b, q in ((u, other.a), (v, other.b))):
                continue
            return "brace"
        return None

    def add(i, j, rod):
        rod_index.put(len(links), [rod])
        links.append((i, j, rod))

    def wall(i, j, d, rescue):
        cap = cfg.brace_rescue_max_neighbors if rescue else cfg.brace_max_neighbors
        if max(len(angles[i]), len(angles[j])) >= cap:
            return "degree"
        z = max(parts[i][0].b[2], parts[j][0].b[2]) + .5
        hi = min(ceiling[i], ceiling[j])
        minimum = d if rescue else d * 1.05
        if hi-z < max(1.3, minimum):
            return "height"
        angle = math.atan2(xy[j][1]-xy[i][1], xy[j][0]-xy[i][0])
        separation = cfg.brace_rescue_min_angle_rad if rescue else .72
        if any(abs(math.remainder(a-prev, 2*math.pi)) < separation
               for k, a in ((i, angle), (j, angle+math.pi)) for prev in angles[k]):
            return "angle"
        if crosses(i, j, edges):
            return "crossing"
        step = max(minimum, cfg.brace_z_step_mm, (hi-z)/max(1, cfg.brace_max_bays_per_wall))
        rods = []
        for bay in range(cfg.brace_max_bays_per_wall):
            upper = min(hi, z+step)
            if upper-z + 1e-9 < minimum:
                break
            directions = [bay % 2]
            if bay == 0 and cfg.brace_bottom_x_bay and min(heights[i], heights[j]) >= 18:
                directions.append(1)
            elif rescue:
                directions.append(1-bay % 2)
            for reverse in directions:
                u, v = (j, i) if reverse else (i, j)
                rod = Member((*xy[u], z), (*xy[v], upper), radius)
                why = conflict(u, v, rod)
                if why:
                    reject[why] += 1
                    continue
                if (not _segment_clear_in_volume(np.asarray(rod.a), np.asarray(rod.b), stack,
                        steps=10, start_step=0, vol_key="dilated_brace_3d")
                        or not engine.envelope_clear(np.asarray(rod.a), np.asarray(rod.b),
                                                     radius+.10, radius+.10)):
                    reject["model"] += 1
                    continue
                rods.append((u, v, rod))
                if rescue:
                    break
            z = upper
        if not rods:
            return "empty_wall"
        # Reserve one upper tie now. Fill out the Warren pattern after coverage.
        add(*rods.pop())
        extras.extend(reversed(rods))
        edges.append((i, j))
        angles[i].append(angle)
        angles[j].append(angle+math.pi)
        connected.update((owner[i], owner[j]))
        return None

    pairs = []
    adjacent = {k: [] for k in groups}
    if cfg.enable_truss_bracing and n >= 2:
        for i, j in cKDTree(xy).query_pairs(max(cfg.brace_max_xy_mm, cfg.brace_rescue_max_xy_mm)):
            if owner[i] == owner[j]:
                continue
            d = math.dist(xy[i], xy[j])
            if d < parts[i][0].r + parts[j][0].r + gap:
                continue
            if cfg.brace_min_xy_mm <= d <= cfg.brace_max_xy_mm:
                pairs.append((d, i, j))
            if cfg.brace_rescue_min_xy_mm <= d <= cfg.brace_rescue_max_xy_mm:
                adjacent[owner[i]].append((d, i, j))
                adjacent[owner[j]].append((d, j, i))

    def risk(k):
        return (max(heights[i] for i in groups[k]), len(groups[k]) == 1)

    # Give each group a first opportunity before allocating second neighbours.
    risk_by_node = {k: risk(k) for k in groups}
    def priority(pair):
        d, i, j = pair
        h, isolated = max(risk_by_node[owner[i]], risk_by_node[owner[j]])
        return (-int(h >= cfg.brace_rescue_free_height_mm and isolated), -h, d, i, j)

    truncated = False
    for fill in (False, True):
        for d, i, j in sorted(pairs, key=priority):
            if len(links) >= budget:
                truncated = True
                break
            if (owner[i] in connected and owner[j] in connected) != fill or (i, j) in edges:
                continue
            reason = wall(i, j, d, False)
            if reason:
                reject[reason] += 1

    attempted = succeeded = 0
    if cfg.enable_truss_bracing and cfg.enable_orphan_pillar_rescue:
        for group in sorted(groups, key=risk, reverse=True):
            if group in connected or risk(group)[0] < cfg.brace_rescue_free_height_mm:
                continue
            attempted += 1
            for d, i, j in sorted(adjacent[group]):
                if len(links) >= budget:
                    truncated = True
                    break
                reason = wall(i, j, d, True)
                if not reason:
                    succeeded += 1
                    break
                reject["rescue_" + reason] += 1
    for i, j, rod in extras:
        if len(links) >= budget:
            truncated = True
            break
        reason = conflict(i, j, rod)
        if reason:
            reject[reason] += 1
        else:
            add(i, j, rod)

    free = free_spans(parts, graph, links)
    # A wall tied only near the plate can still leave the upper shaft free.
    # Split actual unsupported intervals, including constraints transmitted by welds.
    span_rescues = 0
    span_limit = 14. if isinstance(cfg,V074Config) else 25.
    if (cfg.enable_tiered_clearance and cfg.enable_truss_bracing
            and cfg.enable_orphan_pillar_rescue and max(free, default=0.) >= span_limit):
        intervals = free_spans(parts, graph, links, intervals=True)
        for i in sorted(range(n), key=free.__getitem__, reverse=True):
            if len(links) >= budget or free[i] < span_limit:
                break
            lo, hi = intervals[i]
            if hi-lo < span_limit:
                continue
            choices = []
            for d, u, v in adjacent[owner[i]]:
                existing = (u, v) in edges or (v, u) in edges
                angle = math.atan2(xy[v][1]-xy[u][1], xy[v][0]-xy[u][0])
                if not existing and (crosses(u, v, edges) or any(
                        len(angles[k]) >= cfg.brace_rescue_max_neighbors or
                        any(abs(math.remainder(a-prev, 2*math.pi)) < cfg.brace_rescue_min_angle_rad
                            for prev in angles[k]) for k, a in ((u, angle), (v, angle+math.pi)))):
                    continue
                for fraction in (.50, .35, .65, .25, .75):
                    z = lo+fraction*(hi-lo)
                    if z > ceiling[u] or (i != u and not (i in graph[u] and
                            graph[u][i][0] <= z <= graph[u][i][1])):
                        continue
                    for sign in (-1, 1):
                        other_z = z + sign*max(1.3, d*1.1)
                        if parts[v][0].b[2]+.5 <= other_z <= ceiling[v]:
                            choices.append((abs(.5-fraction), d, u, v, z, other_z, angle, existing))
            for _, _, u, v, z, other_z, angle, existing in sorted(choices):
                a, b = np.r_[xy[u], z], np.r_[xy[v], other_z]
                rod = Member(a, b, radius)
                if (conflict(u, v, rod) or not _segment_clear_in_volume(
                        a, b, stack, steps=10, start_step=0, vol_key="dilated_brace_3d")
                        or not engine.envelope_clear(a, b, radius+.10, radius+.10)):
                    continue
                add(u, v, rod)
                if not existing:
                    edges.append((u, v))
                    angles[u].append(angle)
                    angles[v].append(angle+math.pi)
                    connected.update((owner[u], owner[v]))
                span_rescues += 1
                intervals = free_spans(parts, graph, links, intervals=True)
                break
        free = [hi-lo for lo, hi in intervals]
    thickened = 0
    rollbacks = []
    if cfg.enable_tall_pillar_thickening:
        for i in sorted(range(n), key=free.__getitem__, reverse=True):
            if owners is not None and (hasattr(owners[i],"bearing_area") or (cfg.enable_micro_rescue and owners[i].micro)
                    or (cfg.enable_sloped_birth_inboard and owners[i].footprint)
                    or (cfg.enable_apex_seated_contact and owners[i].apex)):
                continue
            sp = specs[i]
            target = max((d for h, d in cfg.pillar_diameter_steps
                          if free[i] >= h and (h != 55 or free[i] > h)), default=0.) / 2
            if target <= sp.pillar_radius:
                continue
            proposed = replace(sp, pillar_radius=target, base_top_radius=target)
            updated = members(proposed, plate_z)
            normal = owners[i].normal if owners is not None else None
            if (index.conflicts(updated[:2], i, gap=gap)
                    or any(i not in (u, v) and any(m.hits(rod, gap) for m in updated[:2])
                           for u, v, rod in links)
                    or not _checked_path(engine, proposed, normal, cfg if owners is None else _contact_cfg(owners[i],cfg),
                                         owners is None or owners[i].surface == "VISIBLE")):
                rollbacks.append(i)
                continue
            specs[i] = proposed
            parts[i] = updated
            index.put(i, updated)
            if owners is not None:
                owners[i].spec = proposed
                owners[i].pillar_diam = 2 * target
            thickened += 1

    collisions = support_interferences(index, graph)
    emitted = {frozenset((u, v)) for u, v, _ in links}
    pillar_hits = sum(third_pillar(rod, i, j, parts, graph, index.near(rod, gap), gap)
                      for i, j, rod in links)
    crossings = sum(crosses(i, j, edges[:k]) for k, (i, j) in enumerate(edges))
    tall = [i for i, h in enumerate(heights) if h >= 15]
    clusters = [k for k, group in groups.items() if len(group) > 1]
    slender = [h / (2 * specs[i].pillar_radius) for i, h in enumerate(free)]
    braces = [BraceSpec(rod.a, rod.b, radius) for _, _, rod in links]
    return braces, dict(
        support_interference_count=len(collisions), support_interferences=collisions,
        free_span_rescue_count=span_rescues, edges_count=len(edges), avg_degree=round(2*len(edges)/max(n, 1), 2),
        xy_edge_crossings=crossings, pillar_interferences=pillar_hits,
        empty_topology_edges=sum(frozenset(e) not in emitted for e in edges),
        tall_pillars_raw=len(tall), tall_unbraced_raw=sum(not angles[i] for i in tall),
        overlapping_pillar_pairs=len(overlaps), structural_cluster_count=len(clusters),
        unbraced_cluster_count=sum(k not in connected for k in clusters),
        structural_clusters=[groups[k] for k in clusters],
        effective_free_height_mm=free, max_effective_free_height_mm=max(free, default=0.),
        max_free_slenderness=max(slender, default=0.),
        high_risk_pillars=[i for i, h in enumerate(free) if h >= 25 and slender[i] > 25],
        orphan_rescue_attempted=attempted, orphan_rescue_succeeded=succeeded,
        orphan_rescue_failed=attempted-succeeded,
        pillar_thickened_count=thickened, pillar_thicken_rollbacks=len(rollbacks),
        pillar_rollback_ids=rollbacks, brace_reject_histogram=dict(reject),
        brace_budget_used=len(links), brace_budget_truncated=truncated)


def _birth_match(stack, key, origin, pt, layer):
    """No nearest-label fallback for a relocated birth contact."""
    if key is None or abs(pt[2] - origin[2]) > min(layer, 0.10):
        return False
    x, y = np.floor((pt[:2] - stack["origin_xy"]) / stack["pixel_mm"]).astype(int)
    labels = stack["layer_labels"][key[0]]
    return (0 <= y < labels.shape[0] and 0 <= x < labels.shape[1]
            and labels[y, x] == key[1] and pt[2] <= stack["zs"][key[0]] + 1e-6)


def _rod_targets(stack, key):
    """Follow an independent unbranched stem by 3D centroid arc length."""
    comps = stack["components"]
    if key not in comps or comps[key].parent_keys or comps[key].area_mm2 > 2.5:
        return []
    length = 0.0
    targets = []
    goal = 2.0
    start = comps[key]
    while True:
        children = stack["_children"].get(key, ())
        if len(children) != 1:
            break
        nxt = comps[children[0]]
        if len(nxt.parent_keys) != 1 or nxt.area_mm2 > 2.5:
            break
        length += math.dist((*start.centroid_xy, start.z), (*nxt.centroid_xy, nxt.z))
        if nxt.area_mm2 < 0.15 and length > 0.5:
            break
        if length >= goal:
            targets.append(nxt)
            goal = length + 3.4
        key, start = children[0], nxt
    if not targets and length >= 1.5:
        targets.append(start)
    return targets


def _rod_contacts(engine, info, index):
    center = np.array([*info.centroid_xy, info.z])
    for i in range(8):
        angle = (i + index * 2) * math.pi / 4
        d = np.array([math.cos(angle), math.sin(angle), 0.0])
        hit = engine.ray_hit_face(center, d, t_min=0.0, max_dist=2.5)
        if hit is not None:
            distance, face = hit
            normal = engine.tri_normals[face]
            if normal @ d > 0.4:
                yield center + distance * d, normal


def _surface_depth(c,cfg):
    if c.surface == "SOLE":
        return cfg.sole_depth
    if c.surface == "MATING":
        return cfg.mating_depth
    if c.surface == "HIDDEN":
        return cfg.hidden_depth
    if cfg.visible_depth_override is not None:
        return cfg.visible_depth_override
    if cfg.adaptive and c.surface == "VISIBLE":
        return adaptive.policy(c, cfg)[1]
    edge = c.role == "thin_edge" or c.tip_diam < min(.22, cfg.body_tip_diam)
    return cfg.visible_edge_depth if edge else cfg.visible_body_depth


def _depth(c, cfg):
    depth = _surface_depth(c, cfg)
    return depth if c.rescue_depth_limit is None else min(c.rescue_depth_limit, depth)


def effective_contact_area(c, z=None):
    """Geometric bearing area before arm compliance and load sharing."""
    if hasattr(c, "early_bearing_area"):
        if c.route_status == "invalid_apex_contact":
            return 0.
        return c.early_bearing_area if z is None or z < c.early_until else c.mature_bearing_area
    if getattr(c,"bearing_area",None) is not None:
        return c.bearing_area
    if c.apex is not None:
        return 0. if c.route_status == "invalid_apex_contact" else c.apex.effective_area_mm2
    return math.pi*(c.tip_diam/2)**2


def _capacity_weight(c):
    if c.plate_area:
        # A bed footprint carries load only along actual descendants. The
        # contact-area formula below must use its measured patch once.
        return c.plate_area/(math.pi*(c.tip_diam/2)**2)
    if c.bridge:
        length = math.dist(c.bridge.p1,c.bridge.p2)
        return .55*abs(c.bridge.p1[2]-c.bridge.p2[2])/max(length,.001)
    if c.knee_xyz is None:
        return 0.
    a = c.spec.contact_xyz if c.spec else c.point
    k = c.knee_xyz
    b = c.spec.standoff_xyz if c.spec else None
    span = math.dist(a,b)+math.dist(b,k) if b else math.dist(a,k)
    # Effective free span in shaft diameters. Extra arm compliance is empirical.
    slender = span/c.pillar_diam
    return max(0.,(a[2]-k[2])/max(.001,span))/(1+.09*max(0.,slender-3)) * (.94 if b else 1.)


def _required_capacity(area, cfg):
    knee = cfg.sublinear_area_knee_mm2
    if cfg.enable_sublinear_load and area > knee:
        return cfg.area_capacity_k * knee * (area/knee)**cfg.sublinear_area_exponent
    return cfg.area_capacity_k * area


def _envelope_offset(xy, center):
    """Shortest lever from the actual contact hull, including line and point hulls."""
    if len(xy) == 1:
        return center-xy[0]
    if len(xy) > 2:
        try:
            hull = ConvexHull(xy)
            if np.all(hull.equations[:, :2] @ center + hull.equations[:, 2] <= 1e-9):
                return np.zeros(2)
            xy = xy[hull.vertices]
        except QhullError:
            axis = np.ptp(xy, axis=0).argmax()
            xy = xy[[xy[:, axis].argmin(), xy[:, axis].argmax()]]
    edges = np.roll(xy, -1, axis=0)-xy
    t = np.clip(((center-xy)*edges).sum(1)/np.maximum(1e-16, (edges*edges).sum(1)), 0, 1)
    offsets = center-xy-edges*t[:, None]
    return offsets[(offsets**2).sum(1).argmin()]


def _load_margins(info, active, cfg, shares=None):
    demand = _required_capacity(info.area_mm2, cfg)
    forces = np.array([effective_contact_area(c, getattr(info, "z", None)) * _capacity_weight(c)
                       * (shares.get(id(c), 1.) if shares else 1.) for c in active])
    capacity = float(forces.sum())
    if capacity <= 0:
        return 0., 0., np.zeros(2)
    ratio = capacity/max(demand, 1e-12)
    center = np.asarray(info.centroid_xy)
    xy = np.array([c.point[:2] for c in active])
    if info.area_mm2 < cfg.eccentricity_min_area_mm2:
        return ratio, math.inf, np.zeros(2)
    if not cfg.enable_moment_envelope_check:
        offset = center-np.average(xy, axis=0, weights=forces)
        return ratio, cfg.max_eccentricity_mm/max(math.hypot(*offset), 1e-12), offset
    positive = forces > 0
    offset = _envelope_offset(xy[positive], center)
    lever = math.hypot(*offset)
    if lever < 1e-9:
        return ratio, math.inf, offset
    # Empirical resisting couple: shaft bending allowance plus paired force
    # about the reaction centroid along the direction of overturning.
    reach = xy @ (offset/lever)
    spread = abs(reach-np.average(reach, weights=forces))
    stiffness = np.array([min(1., (c.pillar_diam/cfg.body_pillar_diam)**4)
                          if not c.bridge else .5 for c in active])
    moment = forces @ (stiffness*cfg.moment_eccentricity_limit_mm + spread)
    return ratio, float(moment/(demand*lever)), offset


def _load_layers(comps, by_key, cfg, *, updates=None):
    """Allocate each upstream contact across its live descendants on this layer.
    A stopped branch releases its share. A merged branch inherits each pin once.
    """
    from itertools import groupby
    previous = {}
    for _, rows in groupby(sorted(comps.items()), key=lambda pair: pair[0][0]):
        current, demands, totals = {}, {}, Counter()
        for key, info in rows:
            active = {id(c): c for c in by_key.get(key, ())}
            for parent in info.parent_keys:
                active.update(previous[parent])
            current[key] = active
            if cfg.enable_moment_envelope_check:
                demands[key] = _required_capacity(info.area_mm2, cfg)
                totals.update(dict.fromkeys(active, demands[key]))
        for key, active in current.items():
            shares = {i: demands[key]/totals[i] for i in active if totals[i] > demands[key]} if demands else {}
            if updates is not None:
                def add(pin):
                    totals[id(pin)] = relay.refresh(pin, by_key, current, key,
                                                     updates["children"], demands, shares)
                updates["add"] = add
            yield key, comps[key], active, shares
        previous = current


def _branch_load_plan(stack, by_key, cfg):
    """Forecast on the birth/hidden layout, before fine stability pins consume space."""
    comps = stack["components"]
    capacity = {}
    for key, info, active, shares in _load_layers(comps, by_key, cfg):
        demand = _required_capacity(info.area_mm2, cfg)
        total = hidden = 0.
        for i, c in active.items():
            force = effective_contact_area(c,info.z)*_capacity_weight(c)*shares.get(i, 1.)
            total += force
            if c.surface != "VISIBLE":
                hidden += force
        capacity[key] = (total/max(demand, 1e-12), hidden/max(demand, 1e-12), demand)
    return adaptive.load_windows(comps, capacity, stack["dz_mm"], cfg)


def _prune_redundant(contacts, checks, cfg, coverage=()):
    """Rollback only against downstream constraints indexed by the removed contact."""
    from collections import defaultdict
    affected, local = defaultdict(list), defaultdict(list)
    for info, active, shares in checks:
        for c in active:
            affected[id(c)].append((info, active, shares))
    for group in coverage:
        for ident in group:
            local[ident].append(group)
    removed = set()
    priority = {"stability": 0, "overhang": 1, "thin_edge": 2, "hidden_anchor": 3}
    optional = [c for c in reversed(contacts) if c.role in priority and not
                (c.locked or c.rod or c.critical or c.bridge or c.surface in ("SOLE", "MATING")
                 or (cfg.enable_branch_reinforcement and c.load_critical))]
    for c in sorted(optional, key=lambda c: (c.surface != "VISIBLE", priority[c.role])):
        key = id(c)
        if any(not (group-removed-{key}) for group in local[key]):
            continue
        if c.role in ("overhang", "thin_edge") and not local[key]:
            continue
        for info, active, shares in affected[key]:
            remaining = [a for a in active if a is not c and id(a) not in removed]
            capacity, moment, _ = _load_margins(info, remaining, cfg, shares)
            if capacity < getattr(cfg,"capacity_target",1.) or moment < 1:
                break
            if isinstance(cfg,V074Config) and cfg.local_coverage and info.z-3 < c.point[2] <= info.z:
                def loss(pins):
                    drop = branch_window(info.z,pins,shares,
                        lambda pin:effective_contact_area(pin,info.z)*_capacity_weight(pin),cfg)
                    return drop["deficit_mm2"] if drop else 0.
                if loss(remaining) > loss([*remaining,c])+1e-9:
                    break
        else:
            removed.add(key)
    return removed


def _load_check(info, active, cfg, shares=None):
    if cfg.enable_moment_envelope_check or cfg.enable_sublinear_load:
        cap, moment, offset = _load_margins(info, active, cfg, shares)
        return cap < getattr(cfg,"capacity_target",1.), bool(moment < 1 and np.any(offset)), offset
    areas = np.array([effective_contact_area(c) * _capacity_weight(c) for c in active])
    capacity = float(areas.sum())
    deficit = capacity < cfg.area_capacity_k * info.area_mm2
    offset = np.zeros(2)
    if capacity and info.area_mm2 >= cfg.eccentricity_min_area_mm2:
        offset = np.asarray(info.centroid_xy) - np.average(
            [c.point[:2] for c in active], axis=0, weights=areas)
    return deficit, bool(np.linalg.norm(offset) > cfg.max_eccentricity_mm), offset


def _island_changes(records, baseline):
    """Compare like-for-like births only. A missing reference is not a clean regression."""
    if baseline is None:
        return dict(new_unanchored_islands=None, recovered_islands=None, anchor_mode_changes=None)

    def identify(record):
        return (record["island_id"], record["source"], tuple(record["comp_key"] or ()),
                tuple(round(x, 5) for x in record["birth_origin"]))

    before = {identify(r): r["mode"] for r in baseline["anchors"]}
    after = {identify(r): r["mode"] for r in records}
    if before.keys() != after.keys():
        raise ValueError("Cannot compare island audits with different birth coordinates or components")
    changes = [dict(island_id=k[0], before=before[k], after=mode)
               for k, mode in after.items() if before[k] != mode]
    return dict(new_unanchored_islands=[r["island_id"] for r in changes if r["after"] == "unanchored"],
                recovered_islands=[r["island_id"] for r in changes if r["before"] == "unanchored"],
                anchor_mode_changes=changes)


def generate_deterministic_supports(
    triangles: np.ndarray,
    plate_z: float,
    *,
    tier: str = "Standard",
    config: SupportTierConfig | None = None,
    raw_triangles: np.ndarray | None = None,
    visible_depth_override: float | None = None,
    tip_mode: str | None = None,
    print_layer_mm: float | None = None,
    baseline_island_audit: dict | None = None,
) -> tuple[list[NewSupportSpec], list[BraceSpec], dict[str, Any]]:
    """Generate physics-calibrated standalone supports + planar Warren truss braces + full audits."""
    t0 = time.time()
    cfg = config or TIER_CONFIGS[tier.lower()]
    if visible_depth_override is not None:
        cfg = replace(cfg,visible_depth_override=visible_depth_override)
    if cfg.visible_depth_override is not None and not 0 <= cfg.visible_depth_override <= .1:
        raise ValueError("Visible depth outside 0..0.1 mm")
    tip_mode = cfg.tip_mode if tip_mode is None else tip_mode
    if tip_mode not in ("single", "selective_dogleg"):
        raise ValueError("Invalid tip mode")
    eff_print_layer = cfg.print_layer_mm if print_layer_mm is None else float(print_layer_mm)
    if not math.isfinite(eff_print_layer) or eff_print_layer <= 0:
        raise ValueError("Print layer must be positive and finite")
    v075 = isinstance(cfg, V075Config)
    v074 = isinstance(cfg,V074Config)
    epic74 = v074 and cfg.epic
    local_coverage = v074 and cfg.local_coverage
    certified = {}
    engine = TriangleSoupEngine(triangles, grid_res=64)
    if v074:
        engine.block_visibility = True
    if cfg.precise_surfaces:
        engine.precise_surfaces = True
    bed = None
    if cfg.enable_plate_geometry:
        lift = engine.z_min + 1. - plate_z
        if cfg.on_plate != (abs(lift) <= 1e-6):
            raise ValueError("on_plate must agree with the physical Z lift")
        bed = BuildPlateContext.from_model(engine.z_min, 0. if cfg.on_plate else lift,
                                           cfg.plate_clearance_mm)
        engine.plate_context = bed
        plate_z = bed.base_z
    t_engine = time.time()

    # Stage 1a: Bulk layer-by-layer connected-component stack (0.06/0.08 mm for minis; adaptive on >36 mm)
    max_span = float((engine.bbox_max - engine.bbox_min).max())
    eff_dz = max(cfg.slice_dz_mm, max_span / 450.0)
    if epic74 and cfg.on_plate and max_span <= 600*eff_print_layer:
        # Preserve physical exposure phase at miniature scale. A 0.001 mm
        # drift in bulk pitch can shift a late hand by a full build plane.
        eff_dz = eff_print_layer
    eff_px = max(cfg.slice_pixel_mm, max_span / 450.0)
    stack = engine.analyze_layer_stack(dz_mm=eff_dz, pixel_mm=eff_px)
    roots = bed.direct_roots(engine, stack, eff_print_layer) if cfg.on_plate else {}

    # Stage 1b: Exact continuous-geometry Morse mesh local-minima verified at ``eff_print_layer`` (0.03 mm)!
    classification = (dict(precise=True, protected_regions=cfg.protected_regions)
                      if cfg.precise_surfaces else {})
    surfaces = classify_surfaces(triangles,raw_triangles,engine=engine,stack=stack,
                                 adjacency=cfg.adaptive, **classification) if cfg.enable_surface_classification else None

    def protected(pt):
        return any(all(box[d] <= pt[d] <= box[d+3] for d in range(3))
                   for box in cfg.protected_regions)

    verified_contacts = {}

    def verify_contact(pt, n):
        if protected(pt):
            return "PROTECTED", 0., "USER_ROI"
        key = (*pt, *n)
        if key in verified_contacts:
            return verified_contacts[key]
        face = face_at(pt, n)
        if face is None or surfaces is None or engine.tri_normals[face]@n < .999:
            return "PROTECTED", 0., "UNCERTAIN"
        label = str(surfaces.labels[face])
        reason = str(surfaces.protection_reason[face])
        if reason not in ("USER_ROI", "UNCERTAIN"):
            reason = contact_reason(engine, surfaces, pt, n)
            if not reason and label not in ("SOLE", "MATING"):
                label = contact_visibility(engine, pt, n)
                if label == "PROTECTED":
                    reason = "OCCLUDED"
        if reason:
            label = "PROTECTED"
        # An exceptional point on a mixed triangle cannot inherit a large inset.
        inset = surfaces.inset(face,pt) if label == surfaces.labels[face] else 0.
        verified_contacts[key] = label, inset, reason
        return verified_contacts[key]

    def surface_at(pt,n):
        if protected(pt):
            return "PROTECTED", 0.
        if surfaces is None:
            return "VISIBLE", math.inf
        hit = engine.ray_hit_face(pt+n*.015,-n,t_min=.0001,max_dist=.04)
        if hit is None or abs(hit[0]-.015)>.006:
            if cfg.precise_surfaces:
                return "PROTECTED", 0.
            return "VISIBLE", math.inf
        face = hit[1]
        label = str(surfaces.labels[face])
        if not cfg.enable_tiered_clearance and label != "MATING":
            return label, math.inf
        return label, surfaces.inset(face,pt)

    def face_at(pt, n):
        if cfg.precise_surfaces:
            if v074:
                hit = engine.ray_hit_face(pt+n*.002,-n,t_min=.00001,max_dist=.004)
                return hit[1] if hit and abs(hit[0]-.002) <= .001 else None
            hit = engine.ray_hit_face(pt+n*.001,-n,t_min=.00001,max_dist=.0011)
            return hit[1] if hit and abs(hit[0]-.001) <= .00002 else None
        hit = engine.ray_hit_face(pt+n*.015,-n,t_min=.0001,max_dist=.04)
        return hit[1] if hit and abs(hit[0]-.015) <= .006 else None

    def nearby_birth(c):
        """Sample real facets, including the low edge of elongated triangles."""
        origin = np.asarray(c.birth_origin)
        delta = np.array([.48, .48, eff_print_layer])
        ids = np.unique(engine._segment_candidates(origin-delta, origin+delta))
        options = []
        if c.comp_key is not None:
            info = stack["components"][c.comp_key]
            # The middle of an actual birth footprint may be the only safe
            # disk centre between two teeth. Verify it by casting onto the wall.
            seed = np.array([*info.centroid_xy, info.z])
            hit = engine.ray_hit_face(seed, [0,0,-1], t_min=0., max_dist=eff_dz)
            if hit is not None and engine.tri_normals[hit[1],2] < -.15:
                seed[2] -= hit[0]
                if (abs(seed-origin) <= delta).all() and _birth_match(
                        stack,c.comp_key,origin,seed,eff_print_layer):
                    yield seed, engine.tri_normals[hit[1]]
            if epic74:
                # Unlike facet centroids, projected subpixels also sample
                # the first sliver of a long triangle at the birth plane.
                label = stack["layer_labels"][c.comp_key[0]]
                x,y = np.floor((origin[:2]-stack["origin_xy"])/eff_px).astype(int)
                left,bottom = max(0,x-5),max(0,y-5)
                iy,ix = np.nonzero(label[bottom:y+6,left:x+6]==c.comp_key[1])
                pixels = np.column_stack((ix+left,iy+bottom))
                if len(pixels):
                    order = np.argsort(((pixels-[x,y])**2).sum(1))
                    for dx in (.5,.20,.80):
                        for px,py in pixels[order[:10]]:
                            seed = np.array([*(stack["origin_xy"]+np.array([px+dx,py+.5])*eff_px), info.z])
                            hit = engine.ray_hit_face(seed,[0,0,-1],t_min=0.,max_dist=eff_dz)
                            if hit and engine.tri_normals[hit[1],2]<-.35:
                                seed[2] -= hit[0]
                                if _birth_match(stack,c.comp_key,origin,seed,eff_print_layer):
                                    options.append((math.dist(seed,origin),tuple(seed),hit[1]))
        for i in ids[engine.tri_normals[ids,2] < -.15]:
            tri = engine.tris[i]
            low = tri[tri[:,2].argmin()]
            for t in (1., .5, .2, .08):
                pt = low + t*(engine.tri_centroids[i]-low)
                if (abs(pt-origin) <= delta).all() and _birth_match(
                        stack, c.comp_key, origin, pt, eff_print_layer):
                    options.append((math.dist(pt,origin), tuple(pt), int(i)))
        for _, xyz, face in sorted(options)[:24]:
            yield np.asarray(xyz), engine.tri_normals[face]

    def epic_size(c, pt, normal):
        t = engine.effective_thickness(pt,normal)
        limit = bridges.epic_diameter(replace(c,normal=normal,eff_thick=t))
        if limit > .16 and engine.thin_edge_class(pt,normal) != "relief":
            return .16
        return limit

    def grade(c):
        if cfg.precise_surfaces and (c.role in ("island","birth_ring","hidden_anchor") or c.load_critical):
            c.surface,c.inset,c.protection_reason = verify_contact(c.point,c.normal)
            if (c.role == "island" and c.comp_key is not None and
                    c.protection_reason in ("INTERNAL","OCCLUDED","UNCERTAIN")):
                for pt,n in nearby_birth(c):
                    label, inset, reason = verify_contact(pt,n)
                    if not reason:
                        c.point,c.normal,c.surface,c.inset,c.protection_reason = pt,n,label,inset,""
                        c.eff_thick = engine.effective_thickness(pt,n)
                        break
        else:
            c.surface,c.inset = surface_at(c.point,c.normal)
        if c.role == "island":
            c.critical = (c.surface == "MATING" or (c.area_growth_15 or 0) >= 4)
            if cfg.adaptive and not c.rod and c.surface != "PROTECTED":
                face = face_at(c.point, c.normal)
                area = _build_descendant_area_at_dz(stack,c.comp_key,1.) or 0.
                c.terminal_birth = bool(surfaces and face is not None and
                    surfaces.terminal_core[face] >= 0 and area >= 2.5)
                if c.terminal_birth:
                    core = surfaces.terminal_core[face]
                    c.terminal_tilt = bool(engine.tri_normals[core,2] > -.8)
                c.critical_birth = bool(c.terminal_birth or adaptive.expanding(
                    area, c.area_growth_15 or 0, c.normal[2] > -.8))
                c.critical |= c.critical_birth
                c.wrist = c.terminal_birth
            elif not cfg.adaptive:
                c.wrist = c.critical and any(math.dist(c.point, p) <= .08 for p in cfg.wrist_births)
        c.tip_diam,c.pillar_diam = _grade_support(c,cfg,engine.z_min)
        if c.surface in ("SOLE","MATING") and not c.rod:
            heavy = c.role == "island" and c.inset >= .3
            c.tip_diam = cfg.heavy_tip_diam if heavy else cfg.secondary_diam
            c.pillar_diam = cfg.heavy_pillar_diam if heavy else cfg.body_pillar_diam
        elif c.surface == "VISIBLE" and c.tip_diam >= cfg.heavy_tip_diam:
            c.tip_diam = cfg.island_min_tip_diam if c.role == "island" else cfg.body_tip_diam
            c.pillar_diam = cfg.body_pillar_diam
        if cfg.enable_proactive_hidden_anchors and not c.rod:
            if heavy_site(c) and c.role in ("island", "sole", "hidden_anchor", "stability"):
                c.tip_diam, c.pillar_diam = cfg.hidden_heavy_tip_diam, cfg.heavy_pillar_diam
            elif c.tip_diam >= .40:
                c.tip_diam = cfg.secondary_diam
        if c.role == "birth_ring":
            c.tip_diam = max(c.tip_diam,.22 if c.critical_birth else cfg.island_min_tip_diam)
        if cfg.adaptive and c.surface == "VISIBLE" and c.critical_birth:
            c.tip_diam = adaptive.policy(c, cfg)[0]
        c.tip_diam = _limit_tip(c, c.tip_diam, cfg)
        if epic74:
            c.tip_diam = epic_size(c,c.point,c.normal)
            # Short miniature columns only. Keep full diameter on tall or
            # heavily loaded branches and a free-height/diameter bound of 18.
            if not (c.load_critical or c.rod or c.wrist):
                height = c.point[2]-bed.bed_z
                c.pillar_diam = min(c.pillar_diam,max(.60,height/18))
        c.penetration_mm = _depth(c,cfg)

    fine_minima = engine.find_fine_mesh_minima(print_layer_mm=eff_print_layer, filter_texture=False)
    t_slice = time.time()

    # Unify raster births + fine mesh minima into explicit IslandRecords (NO blind spatial dropping!).
    islands: list[IslandRecord] = []
    births = sorted(stack["island_births"], key=lambda b: b.z)
    for b in births:
        pt, nrm = engine.lowest_surface_point_in_box(
            b.bbox_xy, b.z - eff_dz * 1.5, b.z + eff_dz * 0.8, b.centroid_xy
        )
        # A centroid fallback from a large triangle can be off the surface.
        # Recover the actual bottom face through an occupied birth pixel.
        key = (b.layer_idx, b.label_id)
        if not _birth_match(stack, key, pt, pt, eff_print_layer) or pt[2] < b.z - eff_dz:
            x0, y0, x1, y1 = np.rint(
                (np.array(b.bbox_xy) - np.tile(stack["origin_xy"], 2)) / eff_px
            ).astype(int)
            labels = stack["layer_labels"][b.layer_idx][y0:y1, x0:x1]
            ys, xs = np.nonzero(labels == b.label_id)
            if len(xs):
                xy = np.column_stack((xs + x0, ys + y0))
                xy = stack["origin_xy"] + (xy + 0.5) * eff_px
                center = xy[np.argmin(np.sum((xy - b.centroid_xy)**2, axis=1))]
                seed = np.array([*center, b.z])
                down = np.array([0., 0., -1.])
                hit = engine.ray_hit_face(seed, down, t_min=0.0, max_dist=eff_dz * 1.5)
                if hit is not None:
                    pt, nrm = seed + down * hit[0], engine.tri_normals[hit[1]]
                if cfg.precise_surfaces and (hit is None or nrm[2] >= 0 or pt[2] < b.z-eff_dz):
                    recovered = engine.birth_pixel_contact(stack, key)
                    if recovered is not None:
                        pt, nrm = recovered
        islands.append(
            IslandRecord(
                island_id=len(islands),
                point=pt,
                normal=nrm,
                z=float(pt[2]),
                area_mm2=round(b.area_mm2, 5),
                source="raster",
                layer_idx=b.layer_idx,
                comp_key=(b.layer_idx, b.label_id),
                bbox_xy=b.bbox_xy,
            )
        )

    fine_added = 0
    for fm in fine_minima:
        pt = fm["point"]
        li, ck = _point_to_component_key(pt, stack)
        # Never merge distinct known birth labels based on proximity alone.
        covered = False
        for isl in islands:
            if ck is not None and isl.comp_key == ck:
                covered = True
                break
            dxy = math.hypot(float(pt[0] - isl.point[0]), float(pt[1] - isl.point[1]))
            dz = abs(float(pt[2] - isl.point[2]))
            if ck == isl.comp_key and dxy <= 0.25 and dz <= eff_print_layer:
                covered = True
                break
        if covered:
            continue
        px, py = float(pt[0]), float(pt[1])
        islands.append(
            IslandRecord(
                island_id=len(islands),
                point=pt,
                normal=fm["normal"],
                z=float(pt[2]),
                area_mm2=float(fm["micro_area_mm2"]),
                source="mesh_minima",
                layer_idx=li,
                comp_key=ck,
                bbox_xy=(px - 0.12, py - 0.12, px + 0.12, py + 0.12),
            )
        )
        fine_added += 1

    filtered = {"raster": 0, "mesh_minima": 0}
    retained = []
    for isl in islands:
        if isl.area_mm2 < 0.06 and engine.is_texture_bump(isl.point, eff_print_layer):
            filtered[isl.source] += 1
        else:
            retained.append(isl)
    islands = retained
    evaluation_start = time.perf_counter()
    carrying = evaluate_self_carrying(engine, stack, islands, cfg, eff_print_layer)
    evaluation_time = time.perf_counter() - evaluation_start
    candidates = {d["island_id"]: d for d in carrying if d["reason"] == "eligible"}
    representatives = {d["island_id"] for d in carrying if d["reason"] == "cluster_anchor"}
    skipped = set()
    rods = {}
    selected: list[SupportCandidate] = []
    selected_pts: list[np.ndarray] = []

    point_index = None
    indexed = 0

    def _too_close(pt: np.ndarray, min_d: float) -> bool:
        nonlocal point_index, indexed
        if len(selected_pts)-indexed >= 24:
            point_index = cKDTree(selected_pts)
            indexed = len(selected_pts)
        if point_index is not None and point_index.query_ball_point(pt, min_d-1e-10):
            return True
        return any(math.dist(pt, q) < min_d for q in selected_pts[indexed:])

    # Lock EVERY distinct island (NEVER drop an island via _too_close!).
    for isl in islands:
        thick = engine.effective_thickness(isl.point, isl.normal)
        a15 = _build_descendant_area_at_dz(stack, isl.comp_key, dz_mm=1.5)
        targets = _rod_targets(stack, isl.comp_key)
        if targets:
            rods[isl.island_id] = targets
        selected.append(
            SupportCandidate(
                rod=bool(targets),
                point=isl.point,
                normal=isl.normal,
                role="island",
                eff_thick=thick,
                birth_area_mm2=isl.area_mm2,
                area_growth_15=a15,
                layer_idx=isl.layer_idx,
                comp_key=isl.comp_key,
                island_id=isl.island_id,
                birth_origin=tuple(map(float, isl.point)),
                birth_z=isl.z,
                cluster_anchor=cfg.enable_self_carrying_filter and isl.island_id in representatives,
            )
        )

    # Stage 2: Downward overhang pool -> thin-edge stitching + steep overhang coverage.
    cand_pts, cand_nrms, cand_faces = _downsample_downward_candidates(
        engine, nz_threshold=cfg.thin_edge_nz_threshold, voxel_mm=0.35, with_faces=True
    )
    z_ord = np.argsort(cand_pts[:, 2]) if len(cand_pts) else np.empty(0, dtype=np.int32)
    cand_faces = cand_faces[z_ord]
    cand_pts = cand_pts[z_ord]
    cand_nrms = cand_nrms[z_ord]
    cand_thicks = _voxel_thickness_estimate(cand_pts, stack).tolist()

    def _overhang_pixels(pt: np.ndarray) -> int:
        front = stack["overhang_front_3d"]
        nz, ny, nx = front.shape
        zs = stack["zs"]
        if nz == 0:
            return 27
        iz = int(np.clip(np.searchsorted(zs, float(pt[2])), 0, nz - 1))
        ix = int(np.clip(math.floor((pt[0] - stack["origin_xy"][0]) / stack["pixel_mm"]), 0, nx - 1))
        iy = int(np.clip(math.floor((pt[1] - stack["origin_xy"][1]) / stack["pixel_mm"]), 0, ny - 1))
        z0, z1 = max(0, iz - 1), min(nz, iz + 2)
        y0, y1 = max(0, iy - 1), min(ny, iy + 2)
        x0, x1 = max(0, ix - 1), min(nx, ix + 2)
        return int(np.count_nonzero(front[z0:z1, y0:y1, x0:x1]))

    direct = {}
    if cfg.on_plate:
        for c in selected:
            if c.comp_key in roots and c.layer_idx == 0 and c.birth_z <= bed.bed_z+eff_dz:
                c.plate_area, c.point = roots[c.comp_key]
                c.surface, c.route_status = "PLATFORM", "plate_direct"
                direct[c.island_id] = c
                candidates.pop(c.island_id, None)
    refined = [c for c in selected if c.island_id not in direct] if direct else selected
    for c in refined:
        grade(c)
        if (cfg.enable_fine_minima_self_carrying and c.island_id in candidates and
                (c.critical or c.rod or c.wrist or c.surface in ("SOLE", "MATING", "PROTECTED")
                 or c.layer_idx == 0 or (c.area_growth_15 or 0) >= 2.5)):
            candidates.pop(c.island_id)["reason"] = "protected_birth"
    withdrawn = 0
    edges, regular, soles, fronts = [], [], [], []
    for pt,nrm,th in zip(cand_pts,cand_nrms,cand_thicks):
        if not _overhang_pixels(pt):
            continue
        thin = th is not None and th <= .65
        if thin:
            exact = engine.effective_thickness(pt,nrm,max_dist=1.0)
            if (exact is None or exact>.85 or
                    (cfg.enable_thin_edge_relief_filter and not cfg.enable_three_class_thin_edge and engine.backed_relief(pt,nrm))):
                thin = False
                withdrawn += 1
        if not thin and nrm[2] > cfg.overhang_nz_threshold:
            continue
        li,ck = _point_to_component_key(pt,stack)
        c = SupportCandidate(pt,nrm,"thin_edge" if thin else "overhang",
                             layer_idx=li,comp_key=ck,eff_thick=th)
        c.surface,c.inset = surface_at(pt,nrm)
        if (not thin and cfg.enable_tiered_clearance and c.surface == "VISIBLE"
                and nrm[2] > cfg.visible_overhang_nz_threshold):
            if cfg.adaptive and nrm[2] <= -.80:
                fronts.append(c)
            continue
        if c.surface == "SOLE" and cfg.enable_sole_budget:
            c.role = "sole"
            soles.append(c)
        elif c.surface != "PROTECTED":
            (edges if thin else regular).append(c)
    t_select = time.time()

    # Stage 5: Single or selective dogleg routing + 3-tier island escalation (nudge + mini-bridge).
    model_center_xy = 0.5 * (engine.bbox_min[:2] + engine.bbox_max[:2])
    specs: list[NewSupportSpec] = []
    cand_to_spec_idx: dict[int, int] = {}
    mini_bridges: list[BraceSpec] = []
    routed_selected: list[SupportCandidate] = []
    route_counts = {"direct": 0, "elbow": 0, "mini_bridge": 0, "blocked_skipped": 0}
    role_counts = {"island": 0, "thin_edge": 0, "overhang": 0, "stability": 0}
    island_anchor_mode: dict[int, str] = dict.fromkeys(direct, "plate_direct")

    failures = {}
    index = SupportIndex()
    arm_rejects = Counter()

    def root_clear(c, pt, diameter, *, omit=None, bridge_top=False):
        for other in routed_selected:
            if other is c or other is omit:
                continue
            if cfg.enable_branch_reinforcement and (c.load_critical or other.load_critical):
                spacing = (cfg.load_spacing_mm if c.load_critical and other.load_critical
                           else cfg.load_ordinary_spacing_mm)
                if math.dist(pt, other.point) < spacing:
                    return False
            blade = c.role == "blade_birth" or other.role == "blade_birth"
            if blade:
                if math.dist(pt, other.point) < cfg.blade_min_center_spacing_mm:
                    return False
                if other.bridge and math.dist(pt, other.bridge.p2) < cfg.blade_min_center_spacing_mm:
                    return False
            if (blade or other.bridge or c.surface not in ("SOLE", "MATING")
                    or other.surface not in ("SOLE", "MATING")):
                gap_limit = (cfg.epic_foot_clearance_mm
                             if epic74 and c.role == "island" and (bridge_top or other.bridge is not None)
                             else cfg.visible_min_root_clearance_mm)
                if _root_gap(pt, diameter, other) < gap_limit:
                    return False
        return True

    rigid_bed = bridges.bed_trunk(stack, roots) if epic74 else {}
    bridge_stats = Counter()
    detailed_rejects = Counter()
    inboard_checks = {}
    apex_checks = {}
    apex_attempts = {}

    def route_apex(c, site, diameter, rejects):
        """Route a certified first segment. Doglegs can change only downstream."""
        stats = apex_attempts[c.island_id]
        p = site.p
        if diameter > cfg.visible_max_tip_diam or not root_clear(c,p,diameter):
            stats["root_clearance"] += 1
            return None
        local = replace(cfg,tip_target_length_mm=1.29,tip_min_length_mm=.95,
                        tip_max_length_mm=1.30)
        upper = _upper_radius(replace(c,tip_diam=diameter),local)
        pil = c.pillar_diam/2
        r = diameter/2
        for dep in sorted(set(cfg.apex_depths_mm)):
            for axis in site.axes():
                a = p-dep*axis
                end = a+axis*local.tip_target_length_mm
                proposed = NewSupportSpec(tuple(a),r,upper,pil,knee_xyz=tuple(end),
                    base_z=plate_z,base_top_radius=pil,base_bot_radius=cfg.base_bot_radius_mm,
                    penetration_mm=dep,max_sub1_length_mm=local.tip_max_length_mm)
                if not safe_apex_cap(site,proposed,stats):
                    continue
                if index.conflicts([members(proposed)[2]]):
                    stats["tip_conflict"] += 1
                    rejects["support_conflict"] += 1
                    continue

                def same_tip(path):
                    return (math.dist(path.tip_end,end) < 1e-7
                            and abs(path.neck-upper) < 1e-8)

                conflicts = rejects["support_conflict"]
                knee,status,bend = _route_one_elbow(
                    engine,stack,p,axis,plate_z,local.tip_target_length_mm,pil,model_center_xy,
                    tip_radius=r,tip_upper_radius=upper,wide_search=True,tip_mode=tip_mode,
                    min_departure_dot=local.min_normal_departure_dot,penetration=dep,
                    rejects=rejects,cfg=local,index=index,visible=True,guard=True,cap_guard=same_tip)
                if knee is None:
                    stats["support_conflict" if rejects["support_conflict"] > conflicts
                          else "no_safe_path"] += 1
                    continue
                actual = replace(proposed,knee_xyz=knee,standoff_xyz=bend,
                                 standoff_radius=upper if bend is not None else None)
                proof = safe_apex_cap(site,actual,stats)
                if (not proof or index.conflicts(members(actual))
                        or not _checked_path(engine,actual,axis,local,True)):
                    continue
                seed = replace(c,point=c.point.copy(),normal=c.normal.copy())
                c.apex, c.locked, c.micro = proof, True, False
                c.tip_diam, c.penetration_mm = diameter, dep
                apex_checks[c.island_id] = (seed,local,actual)
                # Keep the real seed facet normal for classification. The
                # seated geometry has its own separately audited exit axis.
                return p,c.normal,knee,status,bend,local
        return None

    def route_inboard(c, patch, experimental, rejects):
        """Rank actual first-layer footprints, then route without moving the scored tip."""
        if patch is None:
            return None
        sizes = ((.14,(.010,.008,.006)),) if experimental else (
            (.18,(.014,.012)), (.16,(.010,.008,.006)))
        if epic74:
            sizes = () if experimental else ((.16,(.010,.008,.006)),)
        choices = []
        for pt,n,face,walk in patch.candidates():
            if not on_birth_branch(c,pt):
                continue
            verified = False
            for diameter,depths in sizes:
                r = diameter/2
                if (not patch.possible(pt,n,r) or not root_clear(c,pt,diameter)
                        or diameter > cfg.visible_max_tip_diam):
                    continue
                # All supported exits use the same normal first segment.
                # A dogleg may vary the arm and pillar only.
                local = cfg if diameter == .18 else replace(
                    cfg, tip_target_length_mm=1.29, tip_min_length_mm=.95, tip_max_length_mm=1.30)
                pin = replace(c, tip_diam=diameter)
                upper = _upper_radius(pin,local)
                pil = pin.pillar_diam/2
                for depth in depths:
                    if depth > _surface_depth(pin,local)+1e-9:
                        continue
                    a = pt-depth*n
                    end = a+n*local.tip_target_length_mm
                    proposed = NewSupportSpec(tuple(a),r,upper,pil,knee_xyz=tuple(end),
                        base_z=plate_z, base_top_radius=pil, base_bot_radius=cfg.base_bot_radius_mm,
                        penetration_mm=depth, max_sub1_length_mm=local.tip_max_length_mm)
                    proof = patch.prove(pt,n,face,walk,proposed,True)
                    if proof is None:
                        continue
                    if not verified:
                        if verify_contact(pt,n)[0] != "VISIBLE":
                            break
                        verified = True
                    if cone_clear(engine,a,end,r,upper,max(.14,cfg.tip_safe_clearance_mm),(pt,n)):
                        choices.append((proof.rank(diameter),pt,n,face,proposed,local,proof))
        for _,pt,n,face,sp,local,proof in sorted(choices,key=lambda x:x[0],reverse=True):
            def same_tip(path):
                return (math.dist(path.tip_end,sp.knee_xyz) < 1e-7
                        and abs(path.neck-sp.tip_upper_radius) < 1e-8)
            knee,status,bend = _route_one_elbow(
                engine,stack,pt,n,plate_z,local.tip_target_length_mm,sp.pillar_radius,
                model_center_xy,tip_radius=sp.tip_radius,tip_upper_radius=sp.tip_upper_radius,
                min_departure_dot=local.min_normal_departure_dot,wide_search=True,
                tip_mode=tip_mode,penetration=sp.penetration_mm,rejects=rejects,
                cfg=local,index=index,visible=True,guard=True,cap_guard=same_tip)
            if knee is None:
                continue
            actual = replace(sp, knee_xyz=knee, standoff_xyz=bend,
                             standoff_radius=sp.tip_upper_radius if bend is not None else None)
            evidence = patch.prove(pt,n,face,proof.migration_mm,actual,on_birth_branch(c,pt))
            if evidence is None or not _checked_path(engine,actual,n,local,True):
                continue
            c.footprint = evidence
            c.locked = True
            c.tip_diam = 2*sp.tip_radius
            c.rescue_depth_limit = c.penetration_mm = sp.penetration_mm
            inboard_checks[c.island_id] = (patch,face,local,actual)
            return pt,n,knee,status,bend,local
        return None

    def pin_spec(c,pt,n,knee,bend,depth,local):
        upper = _upper_radius(c,cfg,segmented=bend is not None)
        r = c.tip_diam/2
        return NewSupportSpec(tuple(pt-depth*n),r,upper,c.pillar_diam/2,
            knee_xyz=knee,standoff_xyz=bend,
            standoff_radius=_neck(r,upper,c.load_critical) if bend is not None else None,
            max_sub1_length_mm=min(local.tip_max_length_mm,2.2),penetration_mm=depth,
            base_top_radius=c.pillar_diam/2,base_bot_radius=cfg.base_bot_radius_mm,base_z=plate_z)

    def prove_pin(c,pt,n,sp,strong=False,measured=None):
        if c.role == "island" and not _birth_match(stack,c.comp_key,np.asarray(c.birth_origin),pt,eff_print_layer):
            return 0.
        path = SupportPath.resolve(sp)
        return seat_area(engine,surfaces,bed,eff_print_layer,cfg,pt,n,face_at(pt,n),
                         (sp.contact_xyz,path.tip_end,sp.tip_radius,path.neck),
                         birth_z=c.birth_z if c.role=="island" else None,spec=sp,strong=strong,measured=measured,
                         relay_anchor=v075 and getattr(c,"relay_anchor",False),
                         verify_contact=verify_contact)

    def explicit_routes(c, origins, ceiling):
        if not origins or not c.comp_key:
            return
        verified = plate_chain()
        active_keys = {}
        for pin in [*direct.values(), *routed_selected]:
            if pin.spec or pin.bridge_verified or pin.plate_area:
                active_keys.setdefault(pin.comp_key,[]).append(pin)
        host_capacity = {}
        proposals = []
        for pt,n in origins:
            if c.role=="island" and not _birth_match(stack,c.comp_key,np.asarray(c.birth_origin),pt,eff_print_layer):
                continue
            diam = min(ceiling,epic_size(c,pt,n))
            essential = c.role=="island" or (v075 and getattr(c,"relay_anchor",False))
            for plan in bridges.plan_bridges(engine,pt,n,diam,cfg,eff_print_layer,bridge_stats,essential=essential):
                proposals.append((plan,pt,n))

        def accept(row):
            plan,pt,n = row
            b,nb = plan.bridge,np.asarray(plan.host_normal)
            foot = np.asarray(b.p2)+plan.depth*nb
            proposed = replace(c,point=pt,normal=n,bridge=b,bridge_normal=plan.host_normal,
                               penetration_mm=plan.depth,tip_diam=b.radius*2)
            key = bridge_host_key(proposed)
            if key not in verified:
                bridge_stats["unverified_host"] += 1
                return False
            if (protected(b.p2) or verify_contact(pt,n)[2] or verify_contact(foot,nb)[2]
                    or surface_at(foot,nb)[0]=="PROTECTED"
                    or not root_clear(c,pt,proposed.tip_diam,bridge_top=True)
                    or any(min(_root_gap(q,2*b.radius2,x) for q in (b.p2,foot)) <
                           cfg.epic_foot_clearance_mm for x in routed_selected)
                    or any(not bridges.root_pair_clear(proposed,x,cfg) for x in routed_selected)
                    or index.conflicts(_bridge_members(b))):
                bridge_stats["protected_or_conflict"] += 1
                return False
            if not bridges.clear_bridge(engine,b,(n,nb),plan.depth,
                    cfg.epic_bridge_gap_mm,cfg.epic_bridge_gap_mm):
                bridge_stats["clearance"] += 1
                return False
            if not bridges.layer_chain(b,bed.bed_z,eff_print_layer):
                bridge_stats["layer_chain"] += 1
                return False
            areas = []
            for cone,q,nn in zip(bridges.end_views(b),(pt,foot),(n,nb)):
                a,end,r,_ = cone
                face = face_at(q,nn)
                if (engine.micro_thickness(q,nn) is not None and
                        not engine.safe_micro_cap(q,nn,r,plan.depth,end-a,face,surfaces,
                                                  max_departure_deg=cfg.epic_micro_departure_deg)):
                    bridge_stats["backface"] += 1
                    return False
                area = seat_area(engine,surfaces,bed,eff_print_layer,cfg,q,nn,face,cone,
                                 birth_z=c.birth_z if q is pt and c.role=="island" else None,
                                 opposite=len(b.pieces)==1,strong=r>=.12,verify_contact=verify_contact)
                if not area:
                    bridge_stats["top_seat" if q is pt else "foot_seat"] += 1
                    return False
                areas.append(area)
            if not host_capacity:
                for k,info,active,shares in _load_layers(stack["components"],active_keys,cfg):
                    if k in verified:
                        host_capacity[k] = _load_margins(info,list(active.values()),cfg,shares)[:2]
            cap,moment = host_capacity.get(key,(0.,0.))
            span = sum(math.dist(p.p1,p.p2) for p in b.pieces)
            if not bridges.host_supports(span,areas,cap,moment,cfg.capacity_target,
                    rigid_bed.get(key,0.),_required_capacity(stack["components"][key].area_mm2,cfg)):
                bridge_stats["host_load"] += 1
                return False
            certified[id(c)] = (b,min(areas))
            return True

        chosen = bridges.first_accepted(sorted(proposals,key=lambda row:row[0].score),accept)
        if chosen:
            plan,pt,n = chosen
            yield pt,n,plan.bridge,replace(c,bridge_normal=plan.host_normal,
                    penetration_mm=plan.depth,tip_diam=plan.bridge.radius*2)

    island_trials = {}
    def route(c):
        if not v075 or c.role != "island":
            return route_impl(c)
        before = bridge_stats.copy()
        ok = route_impl(c)
        record = island_trials.setdefault(c.island_id, {})
        record["bridge_rejects"] = dict(bridge_stats-before)
        record["route"] = c.route_status
        return ok

    def route_impl(c):
        if not epic74 or c.surface == "PROTECTED":
            return route_once(c)
        # Grade again after optional/load policies and try the smaller,
        # independently validated fallbacks if no large disk can be seated.
        diameter = epic_size(c,c.point,c.normal)
        if c.role == "thin_edge":
            diameter = min(diameter,.16)
        c.tip_diam = diameter
        c.penetration_mm = min(.016,_depth(c,cfg))
        if diameter >= .24:
            z = c.birth_z if c.role=="island" else c.point[2]
            phase = (z-bed.bed_z)/eff_print_layer-.5
            reach = eff_print_layer*(1-phase%1)/max(.70,-c.normal[2])
            c.penetration_mm = min(.026,max(.008,reach+.003))
            if cfg.visible_depth_override is not None:
                c.penetration_mm = min(c.penetration_mm,cfg.visible_depth_override)
        if route_once(c,bridge_ceiling=diameter if diameter<=.16 else None):
            return True
        if diameter > .24 and c.role != "thin_edge" and c.surface != "PROTECTED":
            c.tip_diam = .24
            c.penetration_mm = min(.022,_depth(c,cfg))
            c.route_status = "pending"
            if route_once(c,bridge_ceiling=None):
                failures.pop(c.island_id,None)
                return True
        if diameter > .16 and c.surface != "PROTECTED":
            c.tip_diam = .16
            c.penetration_mm = min(.012,_depth(c,cfg))
            c.route_status = "pending"
            if route_once(c,bridge_ceiling=diameter):
                failures.pop(c.island_id,None)
                return True
        return False

    def route_once(c,bridge_ceiling=None):
        if cfg.on_plate and c.point[2] <= bed.bed_z+1e-5:
            return False
        if cfg.precise_surfaces and c.surface != "PROTECTED":
            label, _, reason = verify_contact(c.point,c.normal)
            if reason:
                c.surface, c.protection_reason = "PROTECTED", reason
            elif label == "VISIBLE" and c.surface != "VISIBLE":
                if c.role in ("hidden_anchor", "sole"):
                    return False
                c.surface, c.inset = label, 0.
                c.tip_diam = _limit_tip(c,c.tip_diam,cfg)
                c.penetration_mm = _depth(c,cfg)
        if c.surface == "PROTECTED":
            if c.role == "island":
                failures[c.island_id] = {"protected": True}
                if cfg.precise_surfaces:
                    failures[c.island_id]["protection_reason"] = c.protection_reason
            return False
        rejects = dict.fromkeys(("reject_dot", "reject_column", "reject_tip", "reject_bridge"), 0)
        if cfg.enable_micro_rescue:
            rejects.update(dict.fromkeys(("cap_depth", "backface", "root_cone", "distal_cone",
                                          "bend", "arm", "column", "support_conflict"), 0))
        if v074:
            rejects.update(departure_angle=0,cap_penetration=0,proximal_cone=0)
        pil_r = c.pillar_diam * 0.5
        tip_r = c.tip_diam * 0.5
        is_isl = c.role == "island"
        local_cfg = _contact_cfg(c, cfg)
        load = cfg.enable_branch_reinforcement and c.load_critical
        anchor = v075 and getattr(c, "relay_anchor", False)
        wide_relay = v075 and getattr(c, "wide_relay", False)
        weak_seats = []
        if epic74:
            local_cfg = replace(local_cfg, visible_max_cap_depth_mm=cfg.visible_max_cap_depth_mm)
        bridge_origins = []
        low_z = cfg.on_plate and c.point[2] < bed.knee_min_z
        micro_site = False
        if cfg.enable_micro_rescue and is_isl and (c.birth_area_mm2 or 0) <= .06:
            micro_site = (engine.micro_thickness(c.point,c.normal) is not None or
                          engine.thin_edge_class(c.point,c.normal) == "wedge")
        origin_face = face_at(c.point,c.normal) if micro_site else None
        def same_skin(pt, normal):
            if not micro_site or surfaces is None or surfaces.shell_id is None:
                return True
            face = face_at(pt,normal)
            return (origin_face is not None and face is not None and
                    surfaces.shell_id[origin_face] == surfaces.shell_id[face] and
                    _birth_match(stack,c.comp_key,np.asarray(c.birth_origin),pt,eff_print_layer))

        def compatible_surface(pt, normal):
            label = verify_contact(pt, normal)[0] if cfg.precise_surfaces else surface_at(pt, normal)[0]
            # A rescue may enter a less exposed zone while retaining the
            # original visible diameter, penetration and departure constraints.
            return label == c.surface or (cfg.enable_tiered_clearance and c.surface == "VISIBLE"
                                          and label in ("SOLE", "MATING", "HIDDEN"))

        def trial(pt, normal, *, rescue=False):
            if micro_site and not same_skin(pt,normal):
                rejects["birth_mismatch"] = rejects.get("birth_mismatch", 0) + 1
                return None, "blocked_skipped", None
            if not root_clear(c, pt, c.tip_diam):
                if (epic74 and is_isl and not rescue and len(bridge_origins)<6
                        and root_clear(c,pt,.15,bridge_top=True)
                        and not any(math.dist(pt,q)<.012 and normal@m>.97 for q,m in bridge_origins)):
                    bridge_origins.append((pt,normal))
                rejects["reject_clearance"] = rejects.get("reject_clearance", 0) + 1
                return None, "blocked_skipped", None
            if c.tip_diam >= .40 and cfg.enable_proactive_hidden_anchors and pt is not c.point:
                if not heavy_site(replace(c, normal=normal, inset=surface_at(pt, normal)[1],
                                           eff_thick=engine.effective_thickness(pt, normal))):
                    return None, "blocked_skipped", None
            if ((is_isl or (epic74 and c.role in ("overhang","stability")))
                    and (not c.micro or epic74 or (v074 and is_isl)) and cfg.enable_tiered_clearance
                    and len(bridge_origins)<(6 if is_isl else 1)):
                if not any(math.dist(pt,q)<(.015 if epic74 else .08) and
                           (not epic74 or normal@m>.97) for q,m in bridge_origins):
                    bridge_origins.append((pt, normal))
            if low_z:
                return None, "blocked_skipped", None
            if epic74 and c.tip_diam > epic_size(c,pt,normal):
                return None, "blocked_skipped", None
            for depth in ((min(c.penetration_mm,.008),) if rescue else _retry_depths(c, cfg)):
                guard = None
                exits = None
                if rescue:
                    face = face_at(pt, normal)
                    entered = pt - normal * depth
                    thin_skin = engine.micro_thickness(pt, normal) is not None
                    if thin_skin:
                        def safe_exit(axis):
                            return engine.safe_micro_cap(pt, normal, tip_r, depth, axis, face, surfaces,
                                max_departure_deg=local_cfg.visible_max_departure_deg)
                    else:
                        def safe_exit(axis):
                            return _cap_ok(entered, entered + axis, tip_r, depth, normal, local_cfg)
                    exit_cfg = local_cfg
                    if v075 and epic74:
                        limit = local_cfg.visible_max_cap_depth_mm
                        hit = engine.ray_hit_face(pt,-normal,t_min=1e-6,max_dist=limit+.002)
                        if hit and engine.tri_normals[hit[1]]@normal < 0:
                            # A narrower angular fan can keep the whole rim
                            # in front of an opposing face. Never waive the gap.
                            exit_cfg = replace(local_cfg,visible_max_cap_depth_mm=hit[0]-.002)
                    exits = [d for d in _rescue_axes(normal, tip_r, depth, exit_cfg) if safe_exit(d)]
                    if not exits:
                        rejects["backface"] += 1
                        continue
                    def guard(path):
                        return safe_exit(np.subtract(path.tip_end, entered))
                elif anchor and c.tip_diam <= .16:
                    exits = [normal, *_rescue_axes(normal,tip_r,depth,local_cfg)]
                elif micro_site:
                    face = face_at(pt,normal)
                    if c.micro and tip_mode == "selective_dogleg":
                        exits = list(engine.micro_axes(pt,normal,tip_r,depth,face,surfaces))
                    if exits == [] or (exits is None and not engine.safe_micro_cap(
                            pt,normal,tip_r,depth,normal,face,surfaces)):
                        rejects["backface"] += 1
                        continue
                    entered = pt-normal*depth
                    def guard(path):
                        return engine.safe_micro_cap(pt, normal, tip_r, depth,
                                                     np.subtract(path.tip_end, entered), face, surfaces)
                result = _route_one_elbow(
                    engine, stack, pt, normal, plate_z,
                    local_cfg.tip_target_length_mm if cfg.enable_rigid_short_tip else cfg.tip_length_mm,
                    pil_r, model_center_xy, tip_radius=tip_r,
                    tip_upper_radius=_upper_radius(c, cfg, segmented=True),
                    straight_upper_radius=_upper_radius(c, cfg),
                    min_departure_dot=cfg.min_normal_departure_dot,
                    wide_search=anchor or wide_relay or is_isl or c.role in ("birth_ring", "blade_birth"), tip_mode=tip_mode,
                    index=index, guard=c.role == "blade_birth", preserve_ring=c.role == "birth_ring",
                    essential=wide_relay or anchor or is_isl or c.role == "birth_ring",
                    penetration=depth, rejects=rejects, cfg=local_cfg, visible=epic74 or c.micro or c.surface == "VISIBLE",
                    load=load, **(dict(micro=c.micro, cap_guard=guard, exit_axes=exits)
                                  if micro_site or rescue or exits is not None else {}))
                for key in ("reject_arm_angle", "reject_arm_xy"):
                    arm_rejects[key] += rejects.pop(key, 0)
                if result[0] is not None:
                    if v075 and is_isl and (rescue or (c.micro and depth <= .010)):
                        sp = pin_spec(c,pt,normal,result[0],result[2],depth,local_cfg)
                        measured = {}
                        early = prove_pin(c,pt,normal,sp,measured=measured)
                        if not _checked_path(engine,sp,normal,local_cfg,True):
                            rejects["early_path"] = rejects.get("early_path",0)+1
                            continue
                        if not early:
                            why = "open_patch" if measured.get("open_patch") else "early_seat"
                            rejects[why] = rejects.get(why,0)+1
                            if (rescue and measured.get("plane_area",0.)>0 and not index.conflicts(members(sp))
                                    and not verify_contact(pt,normal)[2] and guard(SupportPath.resolve(sp))):
                                weak_seats.append((measured,sp,pt,normal,result))
                            continue
                        relay.set_areas(c,early,measured["projected"],eff_print_layer)
                    if epic74 and (anchor or c.tip_diam >= .24):
                        knee,_,bend = result
                        sp = pin_spec(c,pt,normal,knee,bend,depth,local_cfg)
                        proof = prove_pin(c,pt,normal,sp,strong=not anchor or c.tip_diam >= .22)
                        if not proof:
                            rejects["seat"] = rejects.get("seat",0)+1
                            continue
                        if anchor and (index.conflicts(members(sp)) or
                                not _checked_path(engine,sp,normal,local_cfg,True)):
                            continue
                        certified[id(c)] = sp,proof
                    if depth < c.penetration_mm:
                        c.rescue_depth_limit = c.penetration_mm = depth
                    return result
            return None, "blocked_skipped", None

        knee, r_status, bend = trial(c.point, c.normal)

        # Tier 2 escalation for trapped islands: try nudged contact points slightly around the island bottom!
        used_pt = c.point
        used_nrm = c.normal
        lowest_local = None
        if knee is None and v074 and is_isl:
            # Raster birth centroids can sit 0.005-0.015 mm above the true lowest mesh vertex,
            # causing proximal_cone self-collision on rounded heels/rims. Check the true lowest
            # downward vertex nudged slightly onto its most-downward incident face first.
            q_orig = np.asarray(c.birth_origin if c.birth_origin is not None else c.point, float)
            cand_ids = np.unique(engine._segment_candidates(q_orig - .20, q_orig + .20))
            if len(cand_ids):
                cand_ids = cand_ids[engine.tri_normals[cand_ids, 2] < -.25]
                if len(cand_ids):
                    verts = engine.tris[cand_ids].reshape(-1, 3)
                    near_v = verts[np.linalg.norm(verts - q_orig, axis=1) <= .16]
                    if len(near_v):
                        v_low = near_v[int(np.argmin(near_v[:, 2]))]
                        inc = cand_ids[(engine.tris[cand_ids] == v_low).all(2).any(1)]
                        if len(inc):
                            f_best = inc[int(np.argmin(engine.tri_normals[inc, 2]))]
                            n_best = engine.tri_normals[f_best]
                            v_nudged = v_low + .02 * (engine.tri_centroids[f_best] - v_low)
                            if (n_best[2] < -.35 and compatible_surface(v_nudged, n_best)
                                    and _birth_match(stack, c.comp_key, q_orig, v_nudged, eff_print_layer)):
                                lowest_local = (v_nudged, n_best)
                                k_low, st_low, b_low = trial(v_nudged, n_best)
                                if k_low is not None:
                                    knee, r_status, bend = k_low, st_low, b_low
                                    used_pt, used_nrm = v_nudged, n_best
        if knee is None and c.critical_birth and is_isl:
            # Try early alternate normals before accepting a late displaced seed.
            ids = np.unique(engine._segment_candidates(c.point-.21,c.point+.21))
            near = [(float(engine.tri_centroids[i,2]), math.dist(c.point,engine.tri_centroids[i]),i)
                    for i in ids if engine.tri_normals[i,2] < -.3
                    and 0 <= engine.tri_centroids[i,2]-c.birth_z <= .020
                    and math.dist(c.point,engine.tri_centroids[i]) <= .20]
            for _, _, i in sorted(near)[:8]:
                pt, n = engine.tri_centroids[i], engine.tri_normals[i]
                if compatible_surface(pt,n) and _birth_match(stack,c.comp_key,c.point,pt,eff_print_layer):
                    knee, r_status, bend = trial(pt,n)
                    if knee is not None:
                        used_pt, used_nrm = pt,n
                        break
        if knee is None and is_isl:
            for ang in (0.0, 1.05, 2.09, 3.14, 4.19, 5.24):
                ox, oy = 0.22 * math.cos(ang), 0.22 * math.sin(ang)
                nudge_box = (
                    float(c.point[0]) + ox - 0.15,
                    float(c.point[1]) + oy - 0.15,
                    float(c.point[0]) + ox + 0.15,
                    float(c.point[1]) + oy + 0.15,
                )
                npt, nnrm = engine.lowest_surface_point_in_box(
                    nudge_box, float(c.point[2]) - 0.05, float(c.point[2]) + 0.20,
                    (float(c.point[0]) + ox, float(c.point[1]) + oy),
                )
                if not _birth_match(stack, c.comp_key, c.point, npt, eff_print_layer):
                    continue
                if not compatible_surface(npt, nnrm):
                    continue
                if np.allclose(npt, c.point, rtol=0, atol=1e-7):
                    continue
                k2, st2, b2 = trial(npt, nnrm)
                if k2 is not None:
                    knee, r_status, bend = k2, st2, b2
                    used_pt, used_nrm = npt, nnrm
                    break

        # Early rescue stays on the independent component and within the birth window.
        if knee is None and is_isl and (c.critical or cfg.enable_tiered_clearance) and cfg.enable_birth_ring:
            tried = []
            for layer, _, options in edge_windows(engine, np.asarray(c.birth_origin),
                                                   eff_print_layer, layers=BIRTH_LAYERS):
                for pt, normal in options:
                    if (pt[2] > c.birth_z + (.12 if c.critical and not c.critical_birth else eff_print_layer) + 1e-6 or
                            any(math.dist(pt, q) < (.09 if cfg.enable_tiered_clearance else .20) for q in tried) or
                            not compatible_surface(pt, normal) or
                            not (on_birth_branch(c, pt) if c.critical else
                                 _birth_match(stack, c.comp_key, c.point, pt, eff_print_layer))):
                        continue
                    tried.append(pt)
                    knee, r_status, bend = trial(pt, normal)
                    if knee is not None:
                        used_pt, used_nrm = pt, normal
                        break
                if knee is not None:
                    break

        if knee is None and is_isl and cfg.enable_tiered_clearance and c.comp_key:
            # Recover sharp local minima on adjacent facets without jumping
            # to another label, layer, or a more exposed surface.
            span = np.array([.42, .42, eff_print_layer])
            ids = np.unique(engine._segment_candidates(c.point-span, c.point+span))
            near = engine.tri_centroids[ids]
            mask = ((abs(near-c.point) <= span).all(1) & (engine.tri_normals[ids,2] < -.30)
                    & (near[:,2] >= c.birth_z-1e-6))
            faces = ids[mask]
            tried = []
            for face in faces[np.argsort(engine.tri_normals[faces,2])]:
                pt, normal = engine.tri_centroids[face], engine.tri_normals[face]
                if (not _birth_match(stack, c.comp_key, c.point, pt, eff_print_layer)
                        or any(math.dist(pt, q) < .10 for q in tried) or not compatible_surface(pt, normal)):
                    continue
                tried.append(pt)
                knee, r_status, bend = trial(pt, normal)
                if knee is not None:
                    used_pt, used_nrm = pt, normal
                    break
                if len(tried) == 6:
                    break

        if v075 and epic74 and is_isl and knee is None and not low_z and c.comp_key:
            # Walk the birth skin, never jump to an adjacent lip across a gap.
            from itertools import islice
            walks = local_repair.relocations(engine,surfaces,c,c,face_at,tight=True)
            for pt,n in islice(walks, 10):
                if (not _birth_match(stack,c.comp_key,np.asarray(c.birth_origin),pt,eff_print_layer)
                        or not compatible_surface(pt,n)):
                    continue
                knee,r_status,bend = trial(pt,n)
                if knee is not None:
                    used_pt,used_nrm = pt,n
                    break
        patch = None
        if (cfg.enable_sloped_birth_inboard and knee is None and not low_z and bed is not None
                and inboard_eligible(c)):
            patch = BirthPatch.create(engine,surfaces,stack,bed,c,face_at(c.point,c.normal),
                                      eff_print_layer,cfg.protected_regions)
            found = route_inboard(c,patch,False,rejects)
            if found is None and not micro_site and not cfg.enable_apex_seated_contact:
                found = route_inboard(c,patch,True,rejects)
            if found is not None:
                used_pt,used_nrm,knee,r_status,bend,local_cfg = found
                tip_r = c.tip_diam/2

        site = None
        sites = []
        if (cfg.enable_apex_seated_contact and knee is None and not low_z and apex_eligible(c)):
            args = (engine,surfaces,stack,bed,c,face_at(c.point,c.normal),eff_print_layer,cfg)
            if v074:
                apex_attempts[c.island_id] = Counter()
                sites = ApexSite.sites(*args,rejects=apex_attempts[c.island_id])
                site = sites[0] if sites else None
            else:
                site = ApexSite.create(*args)
                sites = [site] if site else []
                apex_attempts[c.island_id] = Counter() if site else Counter(no_valid_apex=1)

        if knee is None and not low_z and (micro_site or site is not None
                or (cfg.enable_apex_seated_contact and patch is not None)):
            # Enumerate diameter before depth. Keep the original pillar, taper
            # and full-path checks. Only the dogleg's overall direction may relax.
            original = replace(c)
            original_cfg = local_cfg
            original_tip = tip_r
            places = [(c.point,c.normal)]
            if micro_site and c.comp_key is not None:
                for pt,n in nearby_birth(c):
                    if (same_skin(pt,n) and not any(math.dist(q,pt)<.005 for q,_ in places)
                            and compatible_surface(pt,n)):
                        places.append((pt,n))
                        if len(places) >= 8:
                            break
            c.micro = micro_site
            local_cfg = replace(local_cfg, tip_target_length_mm=1.30, tip_min_length_mm=.95,
                                tip_max_length_mm=1.30, visible_max_cap_depth_mm=.028)
            for diameter in ((.16,) if epic74 else (.16,.14)):
                if diameter == .14 and patch is not None:
                    found = route_inboard(c,patch,True,rejects)
                    if found is not None:
                        used_pt,used_nrm,knee,r_status,bend,local_cfg = found
                        tip_r = c.tip_diam/2
                        break
                c.tip_diam, tip_r = diameter, diameter/2
                for depth in ((.010,.008,.006) if micro_site else ()):
                    if cfg.visible_depth_override is not None and depth > cfg.visible_depth_override:
                        continue
                    c.penetration_mm = depth
                    for pt,n in places:
                        knee,r_status,bend = trial(pt,n)
                        if knee is not None:
                            c.locked, c.rescue_depth_limit = True, depth
                            used_pt,used_nrm = pt,n
                            break
                    if knee is not None:
                        break
                if knee is None and site is not None:
                    found = next((result for seat in sites
                                  if (result := route_apex(c,seat,diameter,rejects)) is not None),None)
                    if found is not None:
                        used_pt,used_nrm,knee,r_status,bend,local_cfg = found
                if knee is not None:
                    break
            if knee is None:
                c.micro = False
                c.tip_diam,c.penetration_mm = original.tip_diam,original.penetration_mm
                local_cfg,tip_r = original_cfg,original_tip

        if (knee is None and v074 and is_isl and not low_z and not c.load_critical
                and (not epic74 or bridge_ceiling is not None)):
            # This isolated pass is the only plate path that may try >10°.
            # Both the actual writer path and the cap guard see the same limit.
            rescue_origins = []
            if lowest_local is not None:
                v_nudged, n_best = lowest_local
                rescue_origins.append((v_nudged, n_best))
                if root_clear(c, v_nudged, min(.15, c.tip_diam), bridge_top=epic74):
                    bridge_origins.insert(0, (v_nudged, n_best))
            rescue_origins.extend(bridge_origins[:4])
            if not rescue_origins and root_clear(c, c.point, min(.16, c.tip_diam)):
                rescue_origins = [(c.point, c.normal)]
            saved = c.tip_diam, c.penetration_mm, local_cfg
            local_cfg = replace(local_cfg, visible_max_departure_deg=min(20., cfg.rescue_departure_deg))
            sizes = relay.rescue_sizes(saved[0], epic74) if v075 else (
                (.15, .16) if epic74 else (.16, .14))
            for diam in sizes:
                c.tip_diam = diam if v075 else (min(diam, c.tip_diam) if diam >= .16 else diam)
                tip_r = c.tip_diam / 2
                for dep in (relay.rescue_depths(cfg.visible_depth_override) if v075 else (.006, .009)):
                    if cfg.visible_depth_override is not None and dep > cfg.visible_depth_override:
                        continue
                    c.penetration_mm = min(dep, saved[1]) if dep > .006 else dep
                    for pt, nn in rescue_origins:
                        if not _birth_match(stack, c.comp_key, np.asarray(c.birth_origin), pt, eff_print_layer):
                            continue
                        knee, r_status, bend = trial(pt, nn, rescue=True)
                        if knee is not None:
                            used_pt, used_nrm = pt, nn
                            c.locked, c.rescue_depth_limit = True, c.penetration_mm
                            break
                    if knee is not None:
                        break
                if knee is not None:
                    break
            if knee is None and weak_seats:
                measured,sp,used_pt,used_nrm,result = max(weak_seats,key=relay.weak_seat_rank)
                knee,r_status,bend = result
                tip_r = sp.tip_radius
                c.tip_diam = 2*tip_r
                c.locked = True
                c.rescue_depth_limit = c.penetration_mm = sp.penetration_mm
                relay.credit_weak_seat(c,measured,eff_print_layer)
                island_trials.setdefault(c.island_id,{})["weak_fallback"] = measured
            if knee is None:
                c.tip_diam, c.penetration_mm, local_cfg = saved
                tip_r = c.tip_diam / 2

        if v074:
            rejects["proximal_cone"] += rejects.pop("root_cone",0)
            rejects.pop("cap_depth",None)
        if cfg.enable_micro_rescue:
            detailed_rejects.update({k:v for k,v in rejects.items() if not k.startswith("reject_")})
        # Tier 3 escalation for deep-cavity islands: rescue via slender double-needle mini-support bridge!
        if v075 and is_isl:
            stats = island_trials.setdefault(c.island_id, {}).setdefault("rejects", {})
            for name,value in rejects.items():
                if value:
                    stats[name] = stats.get(name,0)+value
        explicit = epic74 and cfg.explicit_epic_bridges
        if knee is None and explicit and bridge_ceiling is None:
            # Only the last diameter pass owns bridge fallback and failure accounting.
            return False
        if knee is None and (is_isl or (explicit and c.role in ("overhang","stability"))):
            origin_limit = 10 if v075 else 6
            if explicit and is_isl and len(bridge_origins)<origin_limit:
                for pt,n in nearby_birth(c):
                    if (same_skin(pt,n) and compatible_surface(pt,n) and root_clear(c,pt,.15,bridge_top=True)
                            and not any(math.dist(pt,q)<.012 and n@m>.97 for q,m in bridge_origins)):
                        bridge_origins.append((pt,n))
                        if len(bridge_origins)==origin_limit:
                            break
            if not cfg.enable_tiered_clearance:
                bridge_origins = [(c.point, c.normal)] if root_clear(c, c.point, c.tip_diam) else []
            elif (c.wrist or c.rod) and not explicit:
                bridge_origins = []
            def legacy_routes():
                for pt, normal in bridge_origins:
                    if v074 and micro_site and not np.array_equal(pt,c.point):
                        continue
                    args = (engine, pt, normal, tip_r, c.penetration_mm)
                    proposal = replace(c)
                    bridge = (_route_mini_support_bridge(*args, cfg, proposal, bridge_stats) if cfg.enable_tiered_clearance
                              else _route_mini_support_bridge(*args))
                    yield pt,normal,bridge,proposal

            for pt,normal,bridge,proposal in (explicit_routes(c,bridge_origins,bridge_ceiling) if explicit else legacy_routes()):
                if bridge is None or protected(bridge.p2) or any(
                        _root_gap(bridge.p2, 2*(bridge.radius2 or bridge.radius), other)
                        < (cfg.epic_foot_clearance_mm if explicit else cfg.visible_min_root_clearance_mm)
                        - 1e-9 for other in routed_selected):
                    continue
                if cfg.enable_tiered_clearance:
                    n_bot = np.asarray(proposal.bridge_normal)
                    foot = np.asarray(bridge.p2) + n_bot*proposal.penetration_mm
                    if cfg.precise_surfaces:
                        if verify_contact(pt,normal)[2] or verify_contact(foot,n_bot)[2]:
                            continue
                        if not explicit and cfg.enable_micro_rescue and any(
                                not engine.safe_micro_cap(q, nn, r, proposal.penetration_mm,
                                     np.subtract(end,a),face_at(q,nn),surfaces)
                                for (a,end,r,_),q,nn in zip(_bridge_cones(bridge),(pt,foot),(normal,n_bot))
                                if engine.micro_thickness(q,nn) is not None):
                            continue
                        proposal.bridge = bridge
                        if bridge_host_key(proposal) is None:
                            continue
                    if (surface_at(foot, n_bot)[0] == "PROTECTED"
                            or index.conflicts(_bridge_members(bridge))):
                        continue
                    c.bridge_normal = proposal.bridge_normal
                    c.point, c.normal = pt, normal
                    c.penetration_mm, c.tip_diam = proposal.penetration_mm, proposal.tip_diam
                c.bridge = bridge
                if explicit:
                    c.bearing_area = certified[id(c)][1]
                    c.bridge_verified = True
                    c.locked = True
                selected_pts.append(c.point)
                mini_bridges.append(bridge)
                index.put(-len(mini_bridges), _bridge_members(bridge))
                route_counts["mini_bridge"] += 1
                role_counts[c.role] = role_counts.get(c.role,0)+1
                c.route_status = "mini_bridge"
                routed_selected.append(c)
                if c.island_id is not None:
                    island_anchor_mode[c.island_id] = "mini_bridge"
                return True
            if not is_isl:
                c.route_status = "blocked_skipped"
                return False
            rejects["reject_bridge"] += 1
            if low_z:
                rejects["reason"] = "low_z_unroutable"
            elif micro_site:
                rejects["reason"] = "micro_contact_infeasible"
            if c.island_id in apex_attempts:
                rejects["apex_rejections"] = dict(apex_attempts[c.island_id])
                if site is not None:
                    rejects["apex_failure"] = "apex_contact_infeasible"
            if cfg.enable_sloped_birth_inboard and not low_z:
                if exclusion := inboard_exclusion(c):
                    rejects["inboard_excluded_by"] = exclusion
                elif inboard_eligible(c):
                    rejects["inboard_failure"] = "no_valid_patch" if patch is None else "no_proven_route"
            failures[c.island_id] = rejects

        route_counts[r_status] = route_counts.get(r_status, 0) + 1
        if knee is None:
            c.route_status = "blocked_skipped"
            return False

        inward = -used_nrm
        in_norm = float(np.linalg.norm(inward))
        inward = inward / in_norm if in_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
        contact = used_pt + inward * c.penetration_mm
        tip_up_r = _upper_radius(c, cfg, segmented=bend is not None)

        if cfg.enable_proactive_hidden_anchors and used_pt is not c.point and c.apex is None:
            c.eff_thick = engine.effective_thickness(used_pt, used_nrm)
            new_label, c.inset = surface_at(used_pt, used_nrm)
            if c.surface != "VISIBLE":
                c.surface = new_label
        c.point = used_pt
        c.normal = used_nrm
        c.knee_xyz = knee
        c.route_status = r_status
        role_counts[c.role] = role_counts.get(c.role, 0) + 1
        routed_selected.append(c)
        if is_isl and c.island_id is not None:
            island_anchor_mode[c.island_id] = "plate"

        cand_to_spec_idx[id(c)] = len(specs)
        # Retain the exact frozen spec whose writer geometry was proved.
        inboard = cfg.enable_sloped_birth_inboard and c.footprint is not None
        seated = cfg.enable_apex_seated_contact and c.apex is not None
        specs.append(certified[id(c)][0] if id(c) in certified else
                     apex_checks[c.island_id][2] if seated else
                     inboard_checks[c.island_id][3] if inboard else NewSupportSpec(
                contact_xyz=(float(contact[0]), float(contact[1]), float(contact[2])),
                knee_xyz=knee,
                standoff_xyz=bend,
                standoff_radius=_neck(tip_r,tip_up_r,load) if bend is not None else None,
                max_sub1_length_mm=min(local_cfg.tip_max_length_mm,2.2),
                penetration_mm=c.penetration_mm,
                tip_radius=tip_r,
                tip_upper_radius=tip_up_r,
                pillar_radius=pil_r,
                base_top_radius=pil_r,
                base_bot_radius=cfg.base_bot_radius_mm,
                base_z=plate_z,
            )
        )

        c.spec = specs[-1]
        if v075:
            if c.footprint:
                relay.set_areas(c,c.footprint.early_contact_area_mm2,
                                c.footprint.contact_area_mm2,eff_print_layer)
            elif hasattr(c,"early_bearing_area"):
                c.early_until = float(c.point[2])+max(.12,3*eff_print_layer)
        if id(c) in certified:
            c.bearing_area = certified[id(c)][1]
            c.locked = True
        index.put(len(specs)-1, members(c.spec), c.role == "blade_birth" or inboard or seated)
        selected_pts.append(c.point)
        return True

    def exact_key(pt):
        """A nearby label across a gap cannot establish a load path."""
        li = int(np.searchsorted(stack["zs"], pt[2]-1e-7))
        ix, iy = np.floor((pt[:2]-stack["origin_xy"])/eff_px).astype(int)
        if li < len(stack["zs"]) and 0 <= ix < stack["nx"] and 0 <= iy < stack["ny"]:
            label = int(stack["layer_labels"][li][iy, ix])
            if label:
                return li, label
        return None

    # Index independent ancestry once for the rescue, expansion and final audit.
    birth_branch = {}
    for key, info in stack["components"].items():
        if not info.parent_keys:
            birth_branch[key] = key
        elif len(info.parent_keys) == 1:
            birth_branch[key] = birth_branch.get(info.parent_keys[0])

    def on_birth_branch(seed, pt):
        key = exact_key(pt)
        return seed.comp_key is not None and (key == seed.comp_key or birth_branch.get(key) == seed.comp_key)

    def bridge_host_key(c):
        pts = [np.asarray(c.bridge.p2, float)]
        if cfg.adaptive and c.bridge_normal is not None:
            n_bot = np.asarray(c.bridge_normal, float)
            step = 0.5 * eff_px
            if engine.ray_first_hit(pts[0], -n_bot, t_min=0.005, max_dist=step) is None:
                pts.append(pts[0] - n_bot * step)
        for p in pts:
            li = int(np.searchsorted(stack["zs"], p[2], side="right")) - 1
            ix, iy = np.floor((p[:2] - stack["origin_xy"]) / eff_px).astype(int)
            if (li >= 0 and 0 <= ix < stack["nx"] and 0 <= iy < stack["ny"]
                    and c.comp_key and li < c.comp_key[0]):
                label = int(stack["layer_labels"][li][iy, ix])
                if label:
                    return li, label
        return None

    def plate_chain():
        """Only propagate loads upwards from actual routed contacts, never backwards from a merge."""
        starts = set(roots)
        bridges = {}
        for c in routed_selected:
            if c.route_status == "invalid_apex_contact":
                continue
            if c.spec:
                key = c.comp_key if c.apex or (cfg.enable_sloped_birth_inboard and c.footprint) else exact_key(c.point)
                if key is not None:
                    starts.add(key)
            elif c.bridge:
                c.bridge_verified = False
                host = bridge_host_key(c)
                if host is not None:
                    bridges.setdefault(host, []).append(c)
        verified = set()
        for key, info in stack["components"].items():
            if key in starts or any(p in verified for p in info.parent_keys):
                verified.add(key)
                for bridge in bridges.get(key, ()):
                    bridge.bridge_verified = True
                    starts.add(bridge.comp_key)
        return verified

    defer = cfg.enable_self_carrying_filter and bool(candidates)
    mandatory = sorted(refined, key=lambda c: (not c.wrist, not c.rod)) if cfg.enable_tiered_clearance else refined
    if cfg.enable_apex_seated_contact:
        # Raster labels are assigned by scan order. Resolve ties between
        # ordinary births by actual surface Z before reserving any routes.
        # Keep the slots of protected/critical births and rod priority intact.
        slots = {}
        for i,c in enumerate(mandatory):
            if apex_eligible(c):
                slots.setdefault((c.layer_idx,c.rod),[]).append(i)
        mandatory = list(mandatory)
        for group in slots.values():
            ordered = sorted((mandatory[i] for i in group), key=lambda c: c.point[2])
            for i,c in zip(group,ordered):
                mandatory[i] = c
    for c in mandatory:
        if not defer or c.island_id not in candidates:
            if not route(c) and cfg.enable_proactive_hidden_anchors and c.tip_diam >= .40:
                # Keep the birth even if its wider shaft cannot be routed.
                c.tip_diam, c.pillar_diam = cfg.secondary_diam, cfg.body_pillar_diam
                c.route_status = "pending"
                route(c)
    def live_contacts():
        by_component = {}
        for pin in [*direct.values(),*routed_selected]:
            if pin.comp_key and (pin.plate_area or pin.bridge_verified or
                    (pin.spec and pin.route_status!="invalid_apex_contact")):
                by_component.setdefault(pin.comp_key,[]).append(pin)
        return by_component

    def host_margins(keys):
        return {key:_load_margins(info,list(active.values()),cfg,shares)[:2]
                for key,info,active,shares in _load_layers(stack["components"],live_contacts(),cfg)
                if key in keys}

    if candidates or mini_bridges:
        verified = plate_chain()
        if v074:
            initial_margins = host_margins({d["host_key"] for d in candidates.values()})
        for c in refined:
            detail = candidates.get(c.island_id)
            if detail is None:
                continue
            detail["host_verified"] = detail["host_key"] in verified
            rep = detail.get("representative")
            veto = host_veto(detail,verified,initial_margins,c.eff_thick,cfg) if v074 else None
            if veto:
                detail["reason"] = veto
            elif not detail["host_verified"]:
                detail["reason"] = "unverified_host"
            elif rep is not None and island_anchor_mode.get(rep) != "plate":
                detail["reason"] = "missing_cluster_anchor"
            elif defer:
                skipped.add(c.island_id)
                detail["skipped"] = True
                continue
            if defer:
                route(c)

    repaired_pairs = []
    def repair_pair(target, alternative=None):
        nonlocal point_index,indexed
        conflict = [x for x in routed_selected if
                    _root_gap(target.point,target.tip_diam,x) < cfg.visible_min_root_clearance_mm]
        if alternative is not None and not conflict:
            conflict = [alternative]
        if (len(conflict)!=1 or target.critical or target.rod
                or target.surface not in ("VISIBLE","SOLE","HIDDEN")):
            return
        neighbor = conflict[0]
        if (not neighbor.spec or neighbor.role!="island" or neighbor.surface not in ("VISIBLE","SOLE","HIDDEN")
                or neighbor.critical or neighbor.rod or neighbor.locked or neighbor.apex
                or neighbor.footprint or neighbor.micro or id(neighbor) in certified):
            return
        if v075 and epic74 and (neighbor.tip_diam > .16 or neighbor.plate_area
                or relay.weak(neighbor) or neighbor.comp_key in roots):
            return
        owner = cand_to_spec_idx[id(neighbor)]
        def solve(pin,private):
            pt,n = pin.point,pin.normal
            if (not _birth_match(stack,pin.comp_key,np.asarray(pin.birth_origin),pt,eff_print_layer)
                    or verify_contact(pt,n)[0]!=pin.surface):
                return None
            face = face_at(pt,n)
            pin.eff_thick = engine.effective_thickness(pt,n)
            for diameter in ((.16,) if epic74 else (.16,.14)):
                if v075 and epic74 and (diameter > epic_size(pin,pt,n)
                        or verify_contact(pt,n)[2] or not on_birth_branch(pin,pt)):
                    continue
                if not root_clear(pin,pt,diameter,omit=neighbor):
                    continue
                local = replace(cfg,tip_target_length_mm=1.29,tip_max_length_mm=1.30)
                pin.tip_diam = diameter
                for dep in (.016,.012,.008):
                    if dep > _depth(pin,cfg):
                        continue
                    away = neighbor if pin.island_id==target.island_id else target
                    def diverges(path):
                        if path.arm_start is None:
                            return False
                        u = np.subtract(path.tip_end,pt-dep*n)/path.length
                        arm = np.subtract(path.tip_end,path.arm_start)-.08*u
                        return arm[:2]@(pt-away.point)[:2] > .005
                    knee,status,bend = _route_one_elbow(engine,stack,pt,n,plate_z,1.29,
                        pin.pillar_diam/2,away.point[:2],tip_radius=diameter/2,
                        tip_upper_radius=_upper_radius(pin,cfg,True),
                        straight_upper_radius=_upper_radius(pin,cfg),wide_search=True,
                        min_departure_dot=cfg.min_normal_departure_dot,tip_mode=tip_mode,
                        penetration=dep,cfg=local,index=private,visible=True,guard=True,
                        cap_guard=diverges if tip_mode=="selective_dogleg" else None)
                    if knee is None:
                        continue
                    sp = pin_spec(pin,pt,n,knee,bend,dep,local)
                    axis = np.subtract(SupportPath.resolve(sp).tip_end,sp.contact_xyz)
                    thin_skin = engine.micro_thickness(pt, n) is not None
                    if ((thin_skin and not engine.safe_micro_cap(pt,n,diameter/2,dep,axis,face,surfaces))
                            or not _checked_path(engine,sp,n,local,True)):
                        continue
                    area = prove_pin(pin,pt,n,sp)
                    if area:
                        pin.bearing_area = area
                        pin.penetration_mm,pin.spec,pin.knee_xyz = dep,sp,knee
                        pin.route_status,pin.locked = status,True
                        return pin
            return None

        # The raster birth may land at the very edge of the disk. Keep the
        # original site first, then allow a sub-0.1 mm walk on this birth only.
        seats = [(target.point,target.normal)]
        seats.extend(local_repair.relocations(engine,surfaces,target,neighbor,face_at,tight=True))
        if alternative is not None:
            seats = seats[:6]
        for pt,n in seats:
            tight = replace(target,point=pt,normal=n)
            alternatives = local_repair.relocations(engine,surfaces,neighbor,tight,face_at)
            if alternative is not None:
                # A different elbow may solve a shaft conflict without moving the root.
                from itertools import chain
                alternatives = chain([(neighbor.point,neighbor.normal)],alternatives)
            pair = local_repair.plan_pair(tight,neighbor,owner,index,
                alternatives,solve,
                cfg.visible_min_root_clearance_mm)
            if pair:
                break
        if pair is None:
            return
        # No speculative route touched a live object or support index.
        first,second = pair
        route_counts[neighbor.route_status] -= 1
        slot = next(i for i,x in enumerate(routed_selected) if x is neighbor)
        vars(target).update(vars(first))
        vars(neighbor).update(vars(second))
        selected_pts[slot] = neighbor.point
        selected_pts.append(target.point)
        point_index,indexed = None,0
        specs[owner] = neighbor.spec
        cand_to_spec_idx[id(target)] = len(specs)
        specs.append(target.spec)
        routed_selected.append(target)
        for pin in (neighbor,target):
            index.put(cand_to_spec_idx[id(pin)], members(pin.spec), True)
            certified[id(pin)] = pin.spec,pin.bearing_area
            route_counts[pin.route_status] += 1
        role_counts["island"] += 1
        route_counts["blocked_skipped"] -= 1
        island_anchor_mode[target.island_id] = "plate"
        failures.pop(target.island_id,None)
        repaired_pairs.append([target.island_id,neighbor.island_id])

    if v074 and cfg.repair_birth_pairs:
        for pin in sorted(refined,key=lambda x:x.birth_area_mm2 or 0.):
            if failures.get(pin.island_id,{}).get("reject_clearance") and not (pin.spec or pin.bridge):
                repair_pair(pin)
            if (v075 and epic74 and pin.island_id in failures and not (pin.spec or pin.bridge)
                    and not any(_root_gap(pin.point,pin.tip_diam,x)<cfg.visible_min_root_clearance_mm
                                for x in routed_selected)
                    and pin.comp_key and not pin.protection_reason and not pin.critical):
                # Congestion of the elbow/shaft need not be a root-gap failure.
                nearby = [p for p in routed_selected if p.spec and p.role=="island"
                          and not (p.locked or p.rod or p.critical or relay.weak(p))
                          and id(p) not in certified and p.tip_diam <= .16
                          and math.dist(p.point,pin.point) < 2.6]
                for other in sorted(nearby,key=lambda p:math.dist(p.point,pin.point))[:4]:
                    island_trials.setdefault(pin.island_id,{}).setdefault(
                        "pair_attempts",[]).append(other.island_id)
                    repair_pair(pin,other)
                    if pin.spec:
                        break

    # Local repair of mandatory anchors. Revisit both sides of a conflict
    # with all other anchors fixed. Never remove a sole plate connection.
    if cfg.enable_pillar_avoidance and specs:
        anchors = [c for c in routed_selected if c.spec]
        graph = pillar_clusters([index.parts[i] for i in range(len(specs))], cfg)[2]
        conflicts = support_interferences(index, graph)
        for i in dict.fromkeys(i for row in conflicts for i in reversed(row["supports"]) if i >= 0):
            c, sp = anchors[i], specs[i]
            if ((v075 and hasattr(c,"early_bearing_area")) or id(c) in certified or (cfg.enable_micro_rescue and c.micro) or (cfg.enable_sloped_birth_inboard and c.footprint)
                    or (cfg.enable_apex_seated_contact and c.apex)):
                continue
            old = index.parts[i]
            index.put(i, [])
            knee, status, bend = _route_one_elbow(
                engine, stack, c.point, c.normal, plate_z,
                cfg.tip_target_length_mm if cfg.enable_rigid_short_tip else cfg.tip_length_mm,
                sp.pillar_radius, model_center_xy, tip_radius=sp.tip_radius,
                tip_upper_radius=_upper_radius(c, cfg, segmented=True),
                straight_upper_radius=_upper_radius(c, cfg), min_departure_dot=cfg.min_normal_departure_dot,
                wide_search=True, tip_mode=tip_mode, penetration=c.penetration_mm, cfg=_contact_cfg(c,cfg),
                index=index, essential=False, refine=True, rejects=arm_rejects, visible=c.surface == "VISIBLE")
            if knee is None:
                index.put(i, old)
                continue
            upper = _upper_radius(c, cfg, segmented=bend is not None)
            updated = replace(sp, knee_xyz=knee, standoff_xyz=bend, tip_upper_radius=upper,
                              standoff_radius=_neck(sp.tip_radius, upper) if bend else None)
            index.put(i, members(updated))
            specs[i] = c.spec = updated
            route_counts[c.route_status] -= 1
            route_counts[status] += 1
            c.knee_xyz, c.route_status = knee, status

    excluded_keys = set()
    for isl in islands:
        if isl.island_id in skipped and isl.source == "raster":
            key = isl.comp_key
            while key:
                excluded_keys.add(key)
                children = stack["_children"].get(key, ())
                if len(children) != 1 or len(stack["components"][children[0]].parent_keys) != 1:
                    break
                key = children[0]
    if v074:
        skipped_thickness = {c.island_id:c.eff_thick for c in refined if c.island_id in skipped}
    refined = [c for c in refined if c.island_id not in skipped]

    ring_windows = []
    critical_keys = set()
    if cfg.enable_birth_ring:
        for seed in refined:
            area = _build_descendant_area_at_dz(stack,seed.comp_key,1.) or 0
            tilt = (seed.knee_xyz is not None and
                    (seed.point[2]-seed.knee_xyz[2]) < .8*math.dist(seed.point,seed.knee_xyz))
            # Fire birth_ring ONLY on genuine expanding overhangs/wrists (>=4 mm2, >=2.5 mm2 when tilted, or MATING cuts),
            # never on sub-1mm2 sculpted rivets/studs that merge immediately into the main body!
            if area < 4 and seed.surface != "MATING" and not (tilt and area >= 2.5):
                continue
            frontier = {seed.comp_key} if seed.comp_key is not None else set()
            for _ in range(1+math.ceil(1.5/eff_dz)):
                critical_keys.update(frontier)
                frontier = {child for key in frontier for child in stack.get("_children",{}).get(key,())
                            if set(stack["components"][child].parent_keys) <= frontier}
                if not frontier:
                    break
            anchors = [seed] if seed.spec or seed.bridge_verified else []
            early = len(anchors)
            peak = 0.
            quadrants = 0
            early_area = 0.
            for layer,peak,options in edge_windows(engine,np.asarray(seed.birth_origin),eff_print_layer):
                target = 2 if layer <= 16 else 3 if layer <= 25 else 4
                if seed.terminal_birth and layer >= 25:
                    target = 5 if seed.terminal_tilt else 6
                if not options:
                    continue
                center = np.mean([pt[:2] for pt,_ in options],axis=0)
                def quadrant(pt):
                    return tuple(pt[:2] >= center)
                covered = {quadrant(c.point) for c in anchors}
                # Re-open a slot if the emerging back rim occupies a new sector.
                if layer >= 33 and len(covered)<3 and not (seed.terminal_tilt and quadrants>=3):
                    target = min(6,max(target,len(anchors)+1))
                while options and len(anchors)<target:
                    def priority(pair):
                        pt,n = pair
                        role,inset = surface_at(pt,n)
                        if seed.terminal_birth:
                            return (role=="MATING", quadrant(pt) not in covered, inset>=.3,
                                    min((math.dist(pt,a.point) for a in anchors),default=0))
                        return (role==seed.surface, inset>=.3, quadrant(pt) not in covered,
                                min((math.dist(pt,a.point) for a in anchors),default=0))
                    point,normal = options.pop(max(range(len(options)),key=lambda i:priority(options[i])))
                    if _too_close(point, .72 if seed.terminal_tilt else .65 if seed.terminal_birth else .72 if cfg.enable_tiered_clearance and not seed.wrist else .85) or not on_birth_branch(seed, point):
                        continue
                    li,ck = _point_to_component_key(point,stack)
                    c = SupportCandidate(point,normal,"birth_ring",engine.effective_thickness(point,normal),
                                         layer_idx=li,comp_key=ck, island_id=seed.island_id,
                                         critical_birth=seed.critical_birth, terminal_birth=seed.terminal_birth)
                    grade(c)
                    placed = False
                    if cfg.enable_proactive_hidden_anchors and heavy_site(c):
                        heavy = replace(c, tip_diam=cfg.hidden_heavy_tip_diam,
                                        pillar_diam=cfg.heavy_pillar_diam)
                        if route(heavy):
                            c, placed = heavy, True
                    if placed or route(c):
                        anchors.append(c)
                        covered.add(quadrant(c.point))
                if layer <= 33:
                    quadrants = len(covered)
                    early_area = peak
                    early = len(anchors)
            ring_windows.append(dict(island=seed.island_id, birth_origin=seed.birth_origin,
                                     birth_z=seed.birth_z, early=early,total=len(anchors),peak=peak,
                                     early_area=early_area,trigger_area=area,quadrants=quadrants))

    blade_births = []
    blade_deferred = []
    blade_count = 0
    ring_ids = {w["island"] for w in ring_windows}
    raster_ids = {isl.island_id for isl in islands if isl.source == "raster"}
    if cfg.enable_blade_birth_guard:
        for seed in refined:
            key = seed.comp_key
            if (seed.island_id not in raster_ids or seed.island_id in ring_ids
                    or seed.cluster_anchor or key is None or seed.surface == "PROTECTED"
                    or not (seed.spec or seed.bridge_verified)
                    or seed.birth_area_mm2 > cfg.blade_max_birth_area_mm2
                    or birth_branch.get(key) != key):
                continue
            # Reject early joins cheaply. Never borrow area from the merged host.
            node = key
            while stack["components"][node].z - seed.birth_z < cfg.blade_min_independent_dz_mm:
                children = stack["_children"].get(node, ())
                if len(children) != 1 or birth_branch.get(children[0]) != key:
                    break
                node = children[0]
            if (stack["components"][node].z - seed.birth_z < cfg.blade_min_independent_dz_mm
                    or engine.backed_relief(seed.point, seed.normal)):
                continue
            origin = np.asarray(seed.birth_origin)
            windows = list(blade_windows(engine, origin, eff_print_layer, cfg))
            shape = blade_shape(windows, cfg, eff_print_layer)
            if shape is None:
                continue
            mode, axis, sides = shape
            if len(blade_births) >= cfg.blade_max_auto_births or blade_count >= cfg.blade_max_total_aux:
                blade_deferred.append(seed.island_id)
                continue
            aux = []
            reused = []
            for sign in sides:
                if any(other is not seed and other.spec and on_birth_branch(seed, other.point)
                       and 0 <= other.point[2] - seed.birth_z <= .60
                       and sign * ((other.point[:2]-origin[:2]) @ axis) >= cfg.blade_min_wing_mm
                       for other in routed_selected):
                    reused.append(sign)
                    continue
                if len(aux) >= min(2, cfg.blade_max_aux_per_birth) or blade_count >= cfg.blade_max_total_aux:
                    blade_deferred.append(seed.island_id)
                    break
                options = {}
                for w in windows:
                    for pt, normal, dz in w["options"]:
                        reach = float(sign * ((pt[:2]-origin[:2]) @ axis))
                        if reach >= cfg.blade_min_wing_mm and not _too_close(pt, cfg.blade_min_center_spacing_mm):
                            options.setdefault(tuple(pt[:2]), (dz, reach, pt, normal))
                for dz, reach, pt, normal in sorted(options.values(), key=lambda o: (o[0] > .60, o[0] - .25 * o[1])):
                    if (not on_birth_branch(seed, pt) or engine.backed_relief(pt, normal)
                            or surface_at(pt, normal)[0] == "PROTECTED"):
                        continue
                    ck = exact_key(pt)
                    c = SupportCandidate(pt, normal, "blade_birth", layer_idx=ck[0], comp_key=ck,
                                         island_id=seed.island_id, pillar_diam=cfg.thin_edge_pillar_diam,
                                         penetration_mm=cfg.visible_edge_depth)
                    c.surface, c.inset = surface_at(pt, normal)
                    c.tip_diam = _limit_tip(c, cfg.blade_aux_tip_diam, cfg)
                    if route(c):
                        aux.append(dict(side=sign, actual_dz=dz, xyz=pt.tolist(), projection=sign*reach,
                                        tip_diam=c.tip_diam, penetration_mm=c.penetration_mm,
                                        support_id=cand_to_spec_idx[id(c)]))
                        blade_count += 1
                        break
            covered = set(reused) | {a["side"] for a in aux}
            blade_births.append(dict(island=seed.island_id, birth_origin=seed.birth_origin,
                                     mode=mode, axis=axis.tolist(), aux=aux, reused_sides=reused,
                                     covered=len(covered) == len(sides),
                                     early=sum(a["actual_dz"] <= .60 for a in aux) + len(reused),
                                     first_aux_dz=min((a["actual_dz"] for a in aux), default=None)))

    rod_gaps = []

    def rod_sites(info,rod_idx):
        yield from _rod_contacts(engine,info,rod_idx)
        if v074:
            # Fill angular gaps on the same stem section before recording a gap.
            for offset in (.25,.125,.375):
                yield from _rod_contacts(engine,info,rod_idx+offset)

    def route_rods():
        for island_id, targets in rods.items():
            for rod_idx, info in enumerate(targets):
                key = (info.layer_idx, info.label_id)
                for pt, normal in rod_sites(info,rod_idx):
                    if _point_to_component_key(pt, stack)[1] != key:
                        continue
                    c = SupportCandidate(pt, normal, "rod", rod=True, layer_idx=key[0], comp_key=key,
                                         island_id=island_id)
                    grade(c)
                    if route(c):
                        break
                else:
                    rod_gaps.append({"island_id": island_id, "z": float(info.z)})
    
    if cfg.enable_blade_seam_guard:
        route_rods()

    seam_tracks = []
    if cfg.enable_blade_seam_guard:
        for wing in blade_births:
            for aux in wing["aux"]:
                start = next(c for c in routed_selected
                             if cand_to_spec_idx.get(id(c)) == aux["support_id"])
                samples = [(start.point, start.normal)]
                samples.extend(blade_ridge(engine, stack, wing["birth_origin"], wing["axis"],
                                           aux["side"], start.point))
                if len(samples) > 1:
                    seam_tracks.append((wing["island"], aux["side"], samples))
    blade_ids = {w["island"] for w in blade_births}
    blade_keys = {seed.comp_key for seed in refined if seed.island_id in blade_ids}
    if cfg.enable_three_class_thin_edge:
        retained_edges = []
        ridge_points = [p for _, _, samples in seam_tracks for p, _ in samples]
        ridge_tree = cKDTree(ridge_points) if ridge_points else None
        for c in edges:
            blade = birth_branch.get(c.comp_key) in blade_keys or bool(
                ridge_tree and ridge_tree.query_ball_point(c.point, 1.2))
            kind = engine.thin_edge_class(c.point, c.normal, blade_branch=blade)
            if kind == "relief":
                withdrawn += 1
                if c.normal[2] <= cfg.visible_overhang_nz_threshold:
                    c.role = "overhang"
                    regular.append(c)
            else:
                c.locked = blade
                retained_edges.append(c)
        edges = retained_edges
        regular.sort(key=lambda c: c.point[2])

    buckets = {}
    def tally(pt, reason):
        if cfg.adaptive:
            buckets.setdefault(int((pt[2]-engine.z_min)//3)*3, Counter())[reason] += 1

    if cfg.enable_proactive_hidden_anchors and surfaces is not None:
        # Search the whole downward pool, including regions outside the overhang front.
        occupied = set()
        hidden = np.isin(surfaces.labels[cand_faces], ("SOLE", "MATING", "HIDDEN"))
        for i in np.flatnonzero(hidden & (cand_nrms[:, 2] <= -.65)):
            pt, normal = cand_pts[i], cand_nrms[i]
            cell = tuple(np.floor(pt/1.2))
            if cell in occupied:
                tally(pt, "occupied")
                continue
            label, inset = surface_at(pt, normal)
            if label not in ("HIDDEN", "MATING", "SOLE") or inset < .30 or _too_close(pt, 1.20):
                tally(pt, "inset" if inset < .30 else "surface_or_spacing")
                continue
            li, key = _point_to_component_key(pt, stack)
            if key is None or key in excluded_keys:
                continue
            c = SupportCandidate(pt, normal, "hidden_anchor", engine.effective_thickness(pt, normal),
                                 layer_idx=li, comp_key=key, surface=label, inset=inset)
            if not heavy_site(c):
                tally(pt,"thickness")
                continue
            grade(c)
            if route(c):
                occupied.add(cell)
                tally(pt,"heavy")
            else:
                tally(pt,"route")
    if soles and not cfg.enable_proactive_hidden_anchors:
        xy = np.array([c.point[:2] for c in soles])
        dist = np.full(len(xy),np.inf)
        count = 0
        for c in routed_selected:
            if c.surface == "SOLE":
                count += 1
                dist = np.minimum(dist,np.linalg.norm(xy-c.point[:2],axis=1))
        while count < cfg.sole_budget and dist.max() >= 1.15:
            idx = int(dist.argmax())
            dist[idx] = -1
            c = soles[idx]
            if c.comp_key in excluded_keys or _too_close(c.point,1.1):
                continue
            grade(c)
            if route(c):
                count += 1
                dist = np.minimum(dist,np.linalg.norm(xy-c.point[:2],axis=1))
    if cfg.adaptive and cfg.enable_sole_budget and surfaces:
        def sole_key(c):
            f = face_at(c.point,c.normal)
            if surfaces.sole_group is not None and f is not None:
                return int(surfaces.sole_group[f])
            return c.comp_key

        counts = Counter(sole_key(c) for c in routed_selected if c.surface=="SOLE")
        for c in sorted(soles,key=lambda c:c.point[2]):
            k = sole_key(c)
            if counts[k] >= min(3,cfg.sole_budget) or c.comp_key in excluded_keys or _too_close(c.point,1.1):
                continue
            grade(c)
            if route(c):
                counts[k] += 1

    # Prioritize existing eligible contacts that can also anchor a blocked
    # minimum. Require the same exact label and birth time as the final audit.
    pending = {}
    for seed in refined:
        if not seed.spec and not seed.bridge and seed.comp_key is not None:
            pending.setdefault(seed.comp_key, []).append(seed)

    def covers_pending(c):
        return any(_birth_match(stack, c.comp_key, seed.point, c.point, eff_print_layer)
                   for seed in pending.get(c.comp_key, ()))

    optional = edges + regular

    def ordered_contacts():
        for c in optional:
            if covers_pending(c):
                yield c
                if c.spec:
                    pending[c.comp_key] = [
                        seed for seed in pending[c.comp_key]
                        if not _birth_match(stack, c.comp_key, seed.point, c.point, eff_print_layer)]
        for c in optional:
            if not c.spec and c.route_status == "pending":
                yield c

    exposed_mode = False

    def grade_overhang(c, *, retry=False):
        grade(c)
        if (exposed_mode and c.role == "overhang" and c.surface == "VISIBLE"
                and (retry or c.normal[2] <= cfg.exposed_overhang_nz)
                and not (cfg.enable_three_class_thin_edge and ridge_tree
                         and ridge_tree.query_ball_point(c.point, 2.35))
                and adaptive.continuous_front(stack, c.point, True)):
            # A late exposed lip has little support above its first contact.
            end = c.point[2] >= engine.z_min + .75*(engine.bbox_max[2]-engine.z_min)
            adaptive.exposed_grade(c, cfg, end=end)
            c.penetration_mm = _depth(c, cfg)
            c.locked |= c.exposed_front

    def place_optional(c):
        if c.comp_key in excluded_keys:
            return
        spacing = cfg.thin_edge_spacing_mm if c.role == "thin_edge" else cfg.overhang_spacing_mm
        if cfg.enable_tiered_clearance and c.role == "overhang":
            spacing = cfg.visible_overhang_spacing_mm if c.surface == "VISIBLE" else 2.6
        if (cfg.enable_three_class_thin_edge and c.surface == "VISIBLE" and c.role == "overhang"
                and not covers_pending(c) and _overhang_pixels(c.point) < 4):
            if cfg.adaptive:
                fronts.append(c)
            # Isolated front pixels at a relief edge do not constitute a
            # continuous cantilever. Still eligible for measured load deficits.
            return
        if _too_close(c.point, spacing):
            return
        c.eff_thick = engine.effective_thickness(c.point,c.normal)
        grade_overhang(c)
        c.locked |= covers_pending(c)
        route(c)

    if cfg.adaptive:
        for c in optional:
            if covers_pending(c):
                place_optional(c)
    else:
        for c in ordered_contacts():
            place_optional(c)

    seam_audit = []
    for island_id, side, samples in seam_tracks:
        points = [p for p, _ in samples]
        def gaps_on_ridge():
            return blade_seam(points, [c.point for c in routed_selected if c.spec], cfg.blade_seam_max_gap_mm)
        targets, initial = gaps_on_ridge()
        for _ in range(3):
            if not targets:
                break
            for options in targets:
                for i in options:
                    pt, normal = samples[i]
                    key = exact_key(pt)
                    if key is None or key in excluded_keys or _too_close(pt, cfg.blade_min_center_spacing_mm):
                        continue
                    c = SupportCandidate(pt, normal, "blade_seam", layer_idx=key[0], comp_key=key,
                                         island_id=island_id, locked=True)
                    grade(c)
                    if route(c):
                        break
            targets, _ = gaps_on_ridge()
        _, final_gap = gaps_on_ridge()
        tree = cKDTree(points)
        for c in routed_selected:
            if c.spec and tree.query_ball_point(c.point, .45):
                c.locked = True
        seam_audit.append(dict(island=island_id, side=side, samples=len(samples),
                               initial_gap_mm=initial, max_gap_mm=final_gap))
    if not cfg.enable_blade_seam_guard:
        route_rods()
    if mini_bridges:
        plate_chain()
    # Only verified bridges receive discounted capacity.
    n_layers = len(stack["zs"])
    comps = stack["components"]
    by_key = {}
    for c in routed_selected:
        if c.comp_key is not None and (c.spec or c.bridge_verified):
            by_key.setdefault(c.comp_key, []).append(c)
    layers = np.searchsorted(stack["zs"], cand_pts[:, 2])
    flank_keys = set()
    load_audit = []
    for c in direct.values():
        by_key.setdefault(c.comp_key, []).append(c)
    if not local_coverage and cfg.enable_branch_reinforcement and not cfg.on_plate and any(c.surface == "SOLE" for c in routed_selected):
        # Keep every subsequent decision, including legacy severe upgrades,
        # on the original contact policy for a supported sole.
        cfg = replace(cfg, enable_branch_reinforcement=False, enable_exposed_overhangs=False)
    branch_mode = cfg.enable_branch_reinforcement

    def place_load_anchors(window, downstream, peak):
        keys = set(window) - excluded_keys
        lo, hi = np.searchsorted(layers, [max(0, window[0][0]-2), window[-1][0]+2])
        pool = []
        for i in range(lo, hi):
            pt = cand_pts[i]
            li, key = _point_to_component_key(pt, stack)
            if key in keys:
                pool.append(i)
        if not adaptive.faceted(cand_pts[pool], cand_nrms[pool]):
            return
        # Include the early islands which physically coalesce in this same
        # window, without assigning the projected load to unrelated siblings.
        for key in reversed(window):
            keys.update(k for k in comps[key].parent_keys if k not in excluded_keys)
        flank_keys.update(downstream)
        area = comps[peak].area_mm2
        # Carry half the projected demand on separate structural pins.
        budget = math.ceil(.5*_required_capacity(area, cfg)/(math.pi*(cfg.load_tip_diam/2)**2))
        count = 0
        low = stack["zs"][window[0][0]]-eff_dz
        high = stack["zs"][window[-1][0]]
        for pt, normal in adaptive.load_samples(engine,low,high,cfg):
            if _too_close(pt, cfg.load_ordinary_spacing_mm):
                continue
            if any(c.load_critical and math.dist(c.point, pt) < cfg.load_spacing_mm
                   for c in routed_selected):
                continue
            li, key = _point_to_component_key(pt, stack)
            if key not in keys or surface_at(pt, normal)[0] != "VISIBLE":
                continue
            if cfg.enable_three_class_thin_edge and ridge_tree and ridge_tree.query_ball_point(pt, 1.2):
                continue
            thickness = engine.effective_thickness(pt, normal)
            if thickness is None:
                thickness = engine.effective_thickness(pt, normal, max_dist=2*max_span)
            c = SupportCandidate(pt, normal, "stability", thickness,
                                 layer_idx=li, comp_key=key, locked=True, load_critical=True,
                                 tip_diam=cfg.load_tip_diam, pillar_diam=cfg.body_pillar_diam,
                                 penetration_mm=cfg.load_depth)
            if not adaptive.load_site(engine, c, cfg):
                tally(pt, "load_footprint")
                continue
            if route(c):
                by_key.setdefault(key, []).append(c)
                tally(pt, "load_anchor")
                count += 1
                if count >= budget:
                    break
            else:
                tally(pt, "load_route")
        load_audit.append(dict(start=window[0], end=window[-1], flank_end=downstream[-1], peak=peak,
                               peak_area_mm2=float(area), budget=budget, placed=count))

    if branch_mode:
        for plan in _branch_load_plan(stack, by_key, cfg):
            place_load_anchors(*plan)
    stability_added = capacity_triggers = eccentricity_triggers = 0
    remaining = []
    rollbacks = 0
    unsafe_upgrades = set()
    stride = max(1, round((.35 if local_coverage else .8) / eff_dz))
    window_triggers = []
    if local_coverage:
        stability_trials = RetryGrid(.90,3)
        load_branch = lineages(comps)
    def window_at(key,pins,shares):
        return branch_window(float(stack["zs"][key[0]]),pins,shares,
                             lambda c:effective_contact_area(c,stack["zs"][key[0]])*_capacity_weight(c),cfg)

    attempted = set()
    streak = {}
    stressed = set()
    updates = None
    risks, branch_details, risk_branches = {}, {}, set()
    relay_attempts, relay_counts = Counter(), Counter()
    relay_used = set()
    relay_stages = Counter()
    relay_pools = {}
    relay_scanned = {}
    if v075 and local_coverage:
        updates = {"children": relay.build_children(comps)}
        def forecast():
            for key,info,active,shares in _load_layers(comps,by_key,cfg):
                pins = list(active.values())
                margin = _load_margins(info,pins,cfg,shares)[0]
                drop = window_at(key,pins,shares) if epic74 else None
                yield key,info,pins,margin,drop
        risks,branch_details = relay.risky_runs(forecast(),load_branch,eff_dz,cfg)
        risk_branches = {load_branch[k] for k in risks}
        if risks:
            for wide in sorted({not epic74 and relay.expanded_flank(reason) for reason in risks.values()}):
                pts,normals = _downsample_downward_candidates(
                    engine,-.45 if wide else -.55,.14 if epic74 or wide else .22)
                order = np.argsort(pts[:,2],kind="stable")
                relay_pools[wide] = pts[order],normals[order]

    def place_relay(key,info,active,shares,*,late=False):
        branch = load_branch[key]
        audit = branch_details[branch]
        # Growth fronts may span several height windows. Reserve independent
        # attempts for later, spatially distinct seats once the low rim is busy.
        growth = epic74 and "epic_growth" in audit["triggers"]
        small_limit = 48 if growth else 18
        if relay_counts[branch] >= cfg.relay_budget or relay_attempts[branch] >= (18+small_limit if epic74 else 18):
            return
        margin = _load_margins(info,list(active.values()),cfg,shares)[0]
        if margin >= (.75 if epic74 else .45):
            return
        stages = ("ordinary",)
        if epic74:
            # Avoid consuming the landing zone of a native heavy seat on the
            # same component. Non-growing deficits get small-seat attempts
            # after ordinary support placement has reserved its space.
            native = any(id(c) in certified and c.role=="island" and c.spec
                         and load_branch.get(c.comp_key)==branch and c.tip_diam>=.22
                         for c in active.values())
            if late:
                if growth or margin >= .45 or native:
                    return
                stages = ("small",)
            else:
                stages = ("strong","small") if growth and not native else ("strong",)
        if info.z < relay_scanned.get((branch,late),-math.inf)+.12-1e-8:
            return
        relay_scanned[branch,late] = info.z
        parents = relay.ancestors(comps,key,math.ceil(cfg.relay_lookback_mm/eff_dz))
        wide = not epic74 and relay.expanded_flank(risks[key])
        spacing = relay.relay_spacing(risks[key],active)
        dense_pts,dense_n = relay_pools[wide]
        lo,hi = np.searchsorted(dense_pts[:,2],[info.z-cfg.relay_lookback_mm,info.z+1e-8])
        options = []
        boxes = np.array([comps[k].bbox_xy for k in sorted(parents)])
        inside = ((dense_pts[lo:hi,:2] >= boxes[:,:2].min(axis=0)-eff_px) &
                  (dense_pts[lo:hi,:2] <= boxes[:,2:].max(axis=0)+eff_px)).all(axis=1)
        for i in lo+np.flatnonzero(inside):
            pt,n = dense_pts[i], dense_n[i]
            site = tuple(pt)
            if all((stage,site) in relay_used for stage in stages):
                continue
            k = exact_key(pt)
            if (k not in parents or k in excluded_keys or k in roots
                    or load_branch[k]!=branch or pt[2] <= bed.knee_min_z):
                continue
            if any(math.dist(pt,p.point)<spacing for p in active.values()):
                continue
            label,inset,reason = verify_contact(pt,n)
            if reason or label=="PROTECTED":
                continue
            thickness = engine.effective_thickness(pt,n)
            if not thickness or engine.micro_thickness(pt,n) is not None:
                continue
            pin = SupportCandidate(pt,n,"stability",thickness,layer_idx=k[0],comp_key=k,
                                   surface=label,inset=inset,locked=True)
            if epic74:
                strong,small = relay.epic_grades(n[2],thickness,epic_size(pin,pt,n),
                                                engine.thin_edge_class(pt,n)=="relief")
                grades = (("strong",strong),("small",small))
            else:
                grades = (("ordinary",(.18,.16) if wide and thickness>=.60 else
                           (.18,) if thickness>=.60 else (.16,)),)
            for stage,sizes in grades:
                if stage not in stages or not sizes or (stage,site) in relay_used or not root_clear(pin,pt,sizes[-1]):
                    continue
                score = (label!="VISIBLE",sizes[0],-n[2],info.z-pt[2])
                if growth and stage=="small" and relay_counts[branch]:
                    score = (pt[2],-n[2],sizes[0])
                options.append((stage,score,pin,sizes))
        distinct = len({tuple(pin.point) for _,_,pin,_ in options})
        audit["eligible_sites_peak"] = max(audit.get("eligible_sites_peak",0),distinct)
        # A failed coarse pass never consumes the small-seat budget. Use new
        # candidates so a reduced tip or a rejected proof cannot leak forward.
        for stage in stages:
            candidates = [row for row in options if row[0]==stage]
            for _,_,site_pin,sizes in sorted(candidates,key=lambda row:row[1],reverse=True)[:5]:
                if relay_stages[branch,stage]>=(small_limit if stage=="small" else 18):
                    break
                relay_stages[branch,stage]+=1
                relay_attempts[branch]+=1
                relay_used.add((stage,tuple(site_pin.point)))
                audit.setdefault("attempts_by_grade",{})[stage] = relay_stages[branch,stage]
                before = detailed_rejects.copy()
                before_bridge = bridge_stats.copy()
                placed = False
                for d in sizes:
                    pin = replace(site_pin)
                    grade(pin)
                    pin.wide_relay = wide
                    if epic74:
                        pin.relay_anchor = True
                        pin.tip_diam = d
                        phase = (pin.point[2]-bed.bed_z)/eff_print_layer-.5
                        depth = eff_print_layer*(1-phase%1)/(-pin.normal[2])+.003
                        ceiling = .026 if stage=="strong" else .012 if d==.16 else .016
                        if pin.surface!="VISIBLE":
                            ceiling = min(ceiling,_depth(pin,cfg))
                        if cfg.visible_depth_override is not None:
                            ceiling = min(ceiling,cfg.visible_depth_override)
                        pin.penetration_mm = min(max(.008,depth),ceiling)
                        if stage=="small":
                            pin.pillar_diam = min(pin.pillar_diam,max(.60,(pin.point[2]-bed.bed_z)/18))
                        # The last small diameter can additionally try the explicit
                        # two-ended bridge planner with host and print-chain proofs.
                        placed = route_once(pin,bridge_ceiling=d if d==.16 else None)
                    else:
                        pin.tip_diam = min(d,pin.tip_diam)
                        pin.penetration_mm = _depth(pin,cfg)
                        placed = route(pin)
                    if placed:
                        break
                for name,delta in (("route_rejects",detailed_rejects-before),
                                   ("bridge_rejects",bridge_stats-before_bridge)):
                    stats = audit.setdefault(name,{})
                    for reason,count in delta.items():
                        stats[reason] = stats.get(reason,0)+count
                if placed:
                    updates["add"](pin)
                    relay_counts[branch]+=1
                    audit.setdefault("relays",[]).append(dict(target=key,component=pin.comp_key,
                        xyz=pin.point.tolist(),diameter=pin.tip_diam,certified=id(pin) in certified,
                        grade=stage,route=pin.route_status,nz=float(pin.normal[2]),spacing=spacing,
                        area_mm2=effective_contact_area(pin),before=margin,
                        after=_load_margins(info,list(active.values()),cfg,shares)[0]))
                    return pin

    for key, info, active, shares in _load_layers(comps, by_key, cfg, updates=updates):
        li = key[0]
        if key in risks:
            if place_relay(key,info,active,shares):
                stability_added += 1
            if key not in critical_keys and info.area_mm2 < 3:
                # A bounded relay replaces the broad ordinary search on tiny branches.
                if _load_check(info,list(active.values()),cfg,shares)[0]:
                    remaining.append(dict(component=key,capacity=True,eccentricity=False))
                continue
        if key not in critical_keys and info.area_mm2 < 3:
            continue
        severe = False
        reserve = 0.
        if cfg.adaptive and info.area_mm2 >= 25:
            cap = _load_margins(info,list(active.values()),cfg,shares)[0]
            strong = sum(effective_contact_area(c)*_capacity_weight(c)*shares.get(id(c),1.)
                         for c in active.values() if c.surface != "VISIBLE")
            if cap < .75 and strong < .5*_required_capacity(info.area_mm2,cfg):
                streak[key] = 1+max((streak.get(k,0) for k in info.parent_keys),default=0)
                severe = streak[key] >= max(2,round(.3/eff_dz))
        if severe or (cfg.adaptive and info.area_mm2 >= 25
                      and any(k in stressed for k in info.parent_keys) and strong < (.5 if info.area_mm2>=100 else .3)*_required_capacity(info.area_mm2,cfg)):
            stressed.add(key)
            # Retain a nominal contact floor as a branch expands past the
            # sublinear load knee. Never borrow contacts from a sibling.
            reserve = adaptive.nominal_floor(info.area_mm2) - sum(effective_contact_area(c)*shares.get(id(c),1.)
                                              for c in active.values() if c.spec)
        step = max(1,round(.35/eff_dz)) if key in stressed else stride
        if key not in critical_keys and li % step and len(info.parent_keys) == 1 and stack.get("_children", {}).get(key):
            continue
        drop = window_at(key,active.values(),shares) if local_coverage else None
        if drop:
            window_triggers.append(dict(component=key,**drop))
        need, ecc, offset = _load_check(info, list(active.values()), cfg, shares)
        acute = (local_coverage and need and
                 _load_margins(info,list(active.values()),cfg,shares)[0]<1.)
        if key in stressed and (cap < 1.15 or reserve > 0):
            need = True
        # A drop in newly placed pins alone is normal on a supported wall.
        # Trigger a local check, then spend reinforcement only on a stressed
        # branch, a measured deficit or a near-limit growing section.
        if drop and not (need or ecc):
            margin = _load_margins(info,list(active.values()),cfg,shares)[0]
            if margin >= cfg.capacity_target*1.10 or not any(
                    comps[parent].area_mm2 < info.area_mm2 for parent in info.parent_keys):
                continue
        if not (need or ecc or drop):
            continue
        capacity_triggers += int(need)
        eccentricity_triggers += int(ecc)

        budget = adaptive.budget(max(reserve,_required_capacity(info.area_mm2,cfg)*(1-cap))) if key in stressed else 2
        # Upgrade existing hidden downward supports to secondary/heavy anchors BEFORE adding new marks!
        if need:
            upgradable = [
                ac for ac in active.values()
                if not epic74 and id(ac) not in certified and not (v075 and relay.weak(ac)) and ac.role not in ("blade_birth", "blade_seam")
                and not ac.micro and not ac.plate_area
                and not (cfg.enable_sloped_birth_inboard and ac.footprint)
                and not (cfg.enable_apex_seated_contact and ac.apex)
                and not (branch_mode and ac.load_critical)
                and (not cfg.enable_proactive_hidden_anchors or not ac.rod)
                and id(ac) in cand_to_spec_idx and id(ac) not in unsafe_upgrades
                and float(ac.normal[2]) <= -0.65
                and (ac.eff_thick is None or ac.eff_thick >= 1.5)
                and ac.tip_diam < cfg.heavy_tip_diam - 1e-4
            ]
            upgradable.sort(key=lambda ac: (float(ac.point[2]), float(ac.normal[2])))
            upgraded_n = 0
            for ac in upgradable:
                sp_idx = cand_to_spec_idx[id(ac)]
                sp = specs[sp_idx]
                # Rebuild and recheck the complete upgraded path before committing.
                if (heavy_site(ac) if cfg.enable_proactive_hidden_anchors else
                        ac.surface in ("HIDDEN","SOLE","MATING") and ac.inset >= .3):
                    new_d = cfg.heavy_tip_diam
                    new_pil = max(ac.pillar_diam, cfg.heavy_pillar_diam)
                elif ac.tip_diam < cfg.secondary_diam - 1e-4:
                    new_d = cfg.secondary_diam
                    new_pil = max(ac.pillar_diam, cfg.body_pillar_diam)
                else:
                    continue
                boost = (not branch_mode and severe and adaptive.flat_site(engine, ac)
                         and all(other is ac or math.dist(ac.point,other.point)>=1.6 for other in routed_selected))
                if severe and not boost:
                    tally(ac.point,"upgrade_ineligible")
                if boost:
                    new_d = .24 if cap < .55 else .22
                else:
                    new_d = _limit_tip(ac, new_d, cfg)
                if new_d <= ac.tip_diam or not root_clear(ac, ac.point, new_d):
                    continue
                proposed = replace(ac, tip_diam=new_d, pillar_diam=new_pil, load_critical=boost)
                new_pen = _depth(proposed, cfg)
                upper = _upper_radius(proposed, cfg, segmented=sp.standoff_xyz is not None)
                upgraded = replace(sp,contact_xyz=tuple(ac.point-ac.normal*new_pen),
                    penetration_mm=new_pen,tip_radius=new_d*.5,pillar_radius=new_pil*.5,
                    base_top_radius=new_pil*.5,tip_upper_radius=upper,
                    standoff_radius=_neck(new_d*.5,upper) if sp.standoff_xyz else None)
                # Changing penetration can push an existing overlap past the cap.
                try:
                    clear = (arm_valid(upgraded, cfg, arm_rejects)
                             and not index.conflicts(members(upgraded), sp_idx)
                             and _checked_path(engine, upgraded, ac.normal, _contact_cfg(proposed,cfg), ac.surface == "VISIBLE"))
                except ValueError:
                    clear = False
                if not clear:
                    tally(ac.point,"upgrade_collision")
                    unsafe_upgrades.add(id(ac))
                    rollbacks += 1
                    continue
                specs[sp_idx] = ac.spec = upgraded
                index.put(sp_idx, members(upgraded))
                reserve -= math.pi*(new_d**2-ac.tip_diam**2)*.25*shares.get(id(ac),1.)
                ac.tip_diam,ac.pillar_diam,ac.penetration_mm = new_d,new_pil,new_pen
                ac.load_critical = boost
                tally(ac.point,"upgraded")
                upgraded_n += 1
                need, ecc, offset = _load_check(info, list(active.values()), cfg, shares)
                need |= reserve > 0
                if not (need or ecc) or upgraded_n >= 3:
                    break
            if not (need or ecc or drop):
                continue

        # Restrict recent candidates to actual ancestors, never bbox alone.
        ancestors = {key}
        frontier = {key}
        lookback = max(6, math.ceil((2.5 if key in stressed else 1.2)/eff_dz)) if cfg.enable_sublinear_load else 6
        if drop:
            lookback = max(lookback,math.ceil(drop["window_mm"]/eff_dz))
        for _ in range(lookback):
            frontier = {pk for k in frontier for pk in comps[k].parent_keys}
            ancestors.update(frontier)
        lo, hi = np.searchsorted(layers, [max(0, li - lookback), li + 1])
        x0, y0, x1, y1 = info.bbox_xy
        options = []
        for i in range(lo, hi):
            pt = cand_pts[i]
            if i in attempted or not (x0 - 0.8 <= pt[0] <= x1 + 0.8 and y0 - 0.8 <= pt[1] <= y1 + 0.8):
                continue
            score = -cand_nrms[i, 2]
            if drop and pt[2] > stack["zs"][li]-drop["window_mm"]:
                score += 2.
            if cfg.enable_proactive_hidden_anchors and surfaces is not None:
                # Earlier, near-vertical reactions can serve more checkpoints.
                score += .10*(li-layers[i])/lookback
                if surfaces.labels[cand_faces[i]] in ("SOLE", "MATING", "HIDDEN"):
                    score += 1.
            if ecc:
                score += (pt[:2] - info.centroid_xy) @ offset / np.linalg.norm(offset)
            options.append((-score, i))
        added_here = 0
        tried_here = 0
        for _, i in sorted(options):
            pt, normal = cand_pts[i], cand_nrms[i]
            idx, actual = _point_to_component_key(pt, stack)
            if actual not in ancestors or actual in excluded_keys:
                continue
            if not flank_keys:
                # Legacy ordering is frozen outside qualified load branches.
                attempted.add(i)
            spacing = 1.08 if reserve>0 and info.area_mm2>120 else 1.15 if key in stressed else 1.6
            if local_coverage and tried_here >= max(8,5*budget):
                break
            if local_coverage and (need or ecc):
                spacing = cfg.min_spacing_mm
            if _too_close(pt, max(spacing,cfg.min_spacing_mm)):
                tally(pt,"spacing")
                continue
            if local_coverage:
                if not stability_trials.take(pt,load_branch.get(actual)):
                    continue
                tried_here += 1
            thick_c = engine.effective_thickness(pt, normal)
            c = SupportCandidate(pt, normal, "stability", thick_c,
                                 layer_idx=idx, comp_key=actual)
            grade(c)
            if c.surface == "SOLE" and cfg.enable_sole_budget and not need:
                continue
            attempted.add(i)
            # Capacity reinforcements on thick hidden zones use secondary anchor diameter instead of spamming 0.22 mm!
            if cfg.enable_sublinear_load and c.surface == "VISIBLE":
                c.tip_diam = cfg.visible_max_tip_diam
                c.penetration_mm = _depth(c, cfg)
            if need and (thick_c is None or thick_c >= 1.5) and float(normal[2]) <= -0.65:
                c.tip_diam = _limit_tip(c, max(c.tip_diam, cfg.secondary_diam), cfg)
                c.penetration_mm = _depth(c,cfg)
            if not branch_mode and severe and need and not _too_close(pt,1.6) and adaptive.flat_site(engine,c):
                c.load_critical = True
                c.tip_diam = .24 if cap < .55 else .22
                c.penetration_mm = _depth(c,cfg)
                tally(pt,"flat_candidate")
            placed = False
            if (acute and not epic74 and not c.load_critical and not _too_close(pt,cfg.load_ordinary_spacing_mm)
                    and not any(pin.load_critical and math.dist(pt,pin.point)<cfg.load_spacing_mm
                                for pin in routed_selected) and adaptive.load_site(engine,c,cfg)):
                stronger = replace(c,load_critical=True,locked=True,tip_diam=cfg.load_tip_diam,
                                   penetration_mm=cfg.load_depth,pillar_diam=cfg.body_pillar_diam)
                if route(stronger):
                    c,placed = stronger,True
            if placed or route(c):
                tally(pt,"boost" if c.load_critical else "standard")
                if reserve > 0 or drop:
                    c.locked = True
                stability_added += 1
                added_here += 1
                if updates is None:
                    active[id(c)] = c
                else:
                    updates["add"](c)
                need, ecc, _ = _load_check(info, list(active.values()), cfg, shares)
                reserve -= effective_contact_area(c)
                need |= reserve > 0
                if not (need or ecc) or added_here >= budget:
                    break
        if need or ecc:
            remaining.append({"component": key, "capacity": need, "eccentricity": ecc})

    if local_coverage:
        front_audit = FrontAudit(engine,surfaces,comps,face_at,cfg.front_span_mm,eff_print_layer)
        deficit_branches = {load_branch[row["component"]] for row in remaining}
        front_log = {}
        if v075:
            deficit_branches.update(risk_branches)
            lip_grid = RetryGrid(front_audit.radius, cfg.lip_trials)
            def front_attempt(pin, record):
                before = detailed_rejects.copy()
                bridges_before = bridge_stats.copy()
                ok = route(pin)
                record.setdefault("attempts",[]).append(dict(xyz=pin.point.tolist(), placed=ok,
                    reject=dict(detailed_rejects-before),bridge=dict(bridge_stats-bridges_before)))
                return ok
    if cfg.adaptive:
        def is_exposed():
            return not any(c.surface != "VISIBLE" and c.tip_diam >= cfg.secondary_diam
                           for c in routed_selected)

        exposed_mode = (cfg.enable_exposed_overhangs and is_exposed()
                        and (cfg.on_plate or not any(c.surface == "SOLE" for c in routed_selected)))
        for c in optional:
            if c.route_status == "pending":
                place_optional(c)
        # Inspect continuous shallow overhangs even where the coarse stack
        # aliases the exact candidate out of the 3x3x3 front stencil.
        exposed = is_exposed()
        exposed_mode &= exposed
        if local_coverage:
            # Evaluate each front against only its own surface/branch witnesses.
            exposed_mode = exposed = cfg.enable_exposed_overhangs
        front_nz = cfg.exposed_overhang_nz if exposed_mode else -.80
        if local_coverage:
            front_nz = min(-.75,front_nz)
            # Only this certified continuous pool is eligible for *additional*
            # reinforcement. Ordinary optional placement has already run.
            fronts = []
        cover = cfg.exposed_overhang_cover_mm if exposed_mode else 2.35
        def front_covered(pt,n,flank=False):
            if local_coverage:
                key = _point_to_component_key(pt,stack)[1]
                return bool(front_audit.witnesses(pt,n,key,routed_selected))
            if flank:
                return _too_close(pt, cfg.load_ordinary_spacing_mm) or any(
                    math.dist(pt,c.point) < cfg.load_flank_cover_mm and n @ c.normal > .8
                    and abs((c.point-pt) @ n) < .48 for c in routed_selected)
            if not exposed:
                return _too_close(pt,2.10)
            # Pins on the opposite face or another ledge do not cover
            # this lip. Keep physical spacing independently of coverage.
            return _too_close(pt,1.60) or any(math.dist(pt,c.point)<cover and
                (c.role in ("blade_birth","blade_seam") or (n@c.normal > .8 and abs((c.point-pt)@n)<.48))
                for c in routed_selected)
        front_pts, front_normals = (_downsample_downward_candidates(engine,front_nz,.46 if local_coverage else .23)
                                    if exposed else (cand_pts,cand_nrms))
        witness_samples = []
        def collect_fronts(points, normals, cutoff, *, flank=False):
            for pt,n in zip(points,normals):
                if n[2] > cutoff:
                    continue
                li,key = _point_to_component_key(pt,stack)
                if key is None or (key in flank_keys) != flank:
                    continue
                if local_coverage:
                    if (n[2]>front_nz or key in excluded_keys or (cfg.on_plate and pt[2] <= bed.bed_z+1e-5)
                            or surface_at(pt,n)[0] != "VISIBLE"
                            or not adaptive.continuous_front(stack,pt,True)):
                        continue
                    front_audit.samples.append((pt,n,key))
                elif flank or exposed_mode:
                    witness_samples.append((pt,n))
                if not front_covered(pt,n,flank) and surface_at(pt,n)[0]=="VISIBLE":
                    fronts.append(SupportCandidate(pt,n,"overhang",layer_idx=li,comp_key=key))
                    if v075 and local_coverage:
                        front_log[(tuple(pt),key)] = {"decision":"recheck"}

        if flank_keys:
            # Sloping sidewalls are eligible for ordinary contacts down to the
            # existing thin-edge cutoff. The larger disk still requires -.72.
            pts, normals = _downsample_downward_candidates(engine,cfg.thin_edge_nz_threshold,.23)
            mask = (pts[:,2] <= stack["zs"][max(flank_keys)[0]] + eff_dz)
            collect_fronts(pts[mask], normals[mask], cfg.thin_edge_nz_threshold, flank=True)
        collect_fronts(front_pts, front_normals, front_nz)
        front_pool = fronts if local_coverage else regular + fronts
        if exposed_mode and selected_pts and front_pool:
            distances = cKDTree(selected_pts).query([c.point for c in front_pool])[0]
            front_pool = [front_pool[i] for i in np.argsort(-distances, kind="stable")]
        for c in front_pool:
            if not local_coverage and exposed and cfg.enable_three_class_thin_edge and ridge_tree and ridge_tree.query_ball_point(c.point,2.35):
                continue
            flank = c.comp_key in flank_keys
            if c.comp_key in stressed and not exposed and not flank:
                continue
            if (c.surface != "VISIBLE" or c.spec or c.bridge or c.comp_key in excluded_keys
                    or front_covered(c.point,c.normal,flank)
                    or not adaptive.continuous_front(stack,c.point,exposed or flank)):
                continue
            if local_coverage:
                # Keep baseline density on unaffected branches. A sustained risk
                # permits same-skin spacing, never bypassing the 3-D route checks.
                spacing = (cfg.min_spacing_mm if front_audit.branch.get(c.comp_key) in deficit_branches
                           else .82*cfg.front_span_mm)
                branch = front_audit.branch.get(c.comp_key)
                rescue_front = v075 and branch in risk_branches
                if v075:
                    record = front_log[(tuple(c.point),c.comp_key)]
                    record.update(spacing=spacing,decision="route")
                if (front_audit.same_skin_near(c.point,c.normal,c.comp_key,routed_selected,spacing)
                        if rescue_front else _too_close(c.point,spacing)):
                    if v075:
                        record["decision"] = "skin_spacing" if rescue_front else "spacing"
                    continue
                if not front_audit.retries.take(c.point,branch):
                    if v075:
                        record["decision"] = "retry_budget"
                    continue
            c.eff_thick = engine.effective_thickness(c.point,c.normal)
            grade_overhang(c)
            c.locked = True
            if (front_attempt(c,record) if v075 and local_coverage else route(c)):
                if flank:
                    tally(c.point, "flank")
            elif (exposed_mode and c.exposed_front and (local_coverage or not _too_close(c.point, cover))
                  and c.normal[2] <= front_nz):
                # The steep sample can be at the very vertex of a rolled lip.
                # Allow a sub-cell contact adjustment only on that same skin.
                neighbors = sorted(adaptive.lip_neighbors(engine, c.point, c.normal),
                                   key=lambda pair: pair[1][2])
                limit = cfg.lip_trials if local_coverage and rescue_front else 1 if local_coverage else 8
                for q, n in neighbors[:limit]:
                    if local_coverage and rescue_front:
                        if (n[2]>front_nz or front_audit.same_skin_near(
                                q,n,c.comp_key,routed_selected,spacing)
                                or not front_audit._continuous(q,n,c)):
                            continue
                    elif local_coverage and (n[2]>front_nz or _too_close(q,.82*cfg.front_span_mm)
                            or not front_audit.retries.take(q,front_audit.branch.get(c.comp_key))):
                        continue
                    if (front_covered(q, n) or surface_at(q,n)[0] != "VISIBLE"
                            or _point_to_component_key(q,stack)[1] != c.comp_key
                            or not adaptive.continuous_front(stack,q,True)
                            or (cfg.enable_three_class_thin_edge and ridge_tree
                                and ridge_tree.query_ball_point(q, 2.35))):
                        continue
                    retry = SupportCandidate(q,n,"overhang",engine.effective_thickness(q,n),
                                             layer_idx=c.layer_idx,comp_key=c.comp_key,locked=True)
                    grade_overhang(retry, retry=True)
                    if not retry.exposed_front:
                        continue
                    if local_coverage and rescue_front and not lip_grid.take(q,branch):
                        continue
                    if (front_attempt(retry,record) if v075 and local_coverage else route(retry)):
                        tally(q, "lip_retry")
                        break
    # Revisit sustained shortfalls on the measured ancestral skin with
    # interstitial samples. Never relax root or shaft clearance to fit a pin.
    if local_coverage and remaining and not epic74:
        needed = {row["component"] for row in remaining if row["capacity"]}
        options = {load_branch[key]:[] for key in needed}
        # This extra pass targets only a proven capacity shortfall. The
        # existing hardware gap, root spacing and taper tests remain mandatory.
        relief_spacing = max(.75,cfg.visible_min_root_clearance_mm+cfg.heavy_tip_diam)
        extra_pts,extra_normals = _downsample_downward_candidates(engine,-.60,.22)
        for pt,n in zip(extra_pts,extra_normals):
            if _too_close(pt,relief_spacing):
                continue
            _,k = _point_to_component_key(pt,stack)
            if k not in excluded_keys and load_branch.get(k) in options:
                options[load_branch[k]].append((pt,n,k))
        attempted_extra = RetryGrid(1.,2)
        extra_by_key = live_contacts()
        for key,info,active,shares in _load_layers(comps,extra_by_key,cfg,updates=updates):
            if key not in needed or (key in risks and info.area_mm2 < 3):
                continue
            cap = _load_margins(info,list(active.values()),cfg,shares)[0]
            if cap >= cfg.capacity_target:
                continue
            pool = options[load_branch[key]]
            choices = [(pt,n,k) for pt,n,k in pool if k[0]<=key[0] and info.z-2.5<=pt[2]<=info.z]
            for pt,n,k in sorted(choices,key=lambda row:row[1][2]):
                if _too_close(pt,relief_spacing if cap<1. else cfg.min_spacing_mm) or not attempted_extra.take(pt,load_branch[key]):
                    continue
                c = SupportCandidate(pt,n,"stability",engine.effective_thickness(pt,n),
                                     layer_idx=k[0],comp_key=k,locked=True)
                grade(c)
                if route(c):
                    stability_added += 1
                    if updates is None:
                        active[id(c)] = c
                    else:
                        updates["add"](c)
                    tally(pt,"interstitial")
                    break
    if v075 and epic74 and risks:
        late_contacts = live_contacts()
        for key,info,active,shares in _load_layers(comps,late_contacts,cfg,updates=updates):
            if key in risks and place_relay(key,info,active,shares,late=True):
                stability_added += 1
    checks = []
    if cfg.enable_moment_envelope_check or cfg.enable_global_redundancy_pruning:
        # Backdated reinforcements also affect earlier layers and siblings.
        by_key.clear()
        for c in direct.values():
            by_key.setdefault(c.comp_key, []).append(c)
        for c in routed_selected:
            if c.comp_key and (c.spec or c.bridge_verified):
                by_key.setdefault(c.comp_key, []).append(c)
        checks = [(info, list(active.values()), shares)
                  for key, info, active, shares in _load_layers(comps, by_key, cfg)
                  if key in critical_keys or info.area_mm2 >= 3 or active]
    removed = set()
    if cfg.enable_global_redundancy_pruning and routed_selected:
        # A contact supplying a skipped birth or bridge must remain connected
        # to the platform. Reconstruct a witness chain before tentative removal.
        witnesses = {c.comp_key: c for c in direct.values()}
        for c in routed_selected:
            if c.spec:
                key = c.comp_key if c.apex or (cfg.enable_sloped_birth_inboard and c.footprint) else exact_key(c.point)
                if key:
                    witnesses.setdefault(key, c)
        for key, info in comps.items():
            if key not in witnesses:
                for parent in info.parent_keys:
                    if parent in witnesses:
                        witnesses[key] = witnesses[parent]
                        break
        for k in skipped:
            host = candidates[k]["host_key"]
            if host in witnesses:
                witnesses[host].locked = True
        for c in routed_selected:
            if covers_pending(c):
                c.locked = True
            if c.bridge_verified:
                host = bridge_host_key(c)
                if host in witnesses:
                    witnesses[host].locked = True
        tree = cKDTree([c.point for c in routed_selected])
        coverage = front_audit.groups(routed_selected) if local_coverage else []
        if cfg.adaptive and (exposed_mode or flank_keys):
            # Stability pins can be the only witness for a front which was
            # suppressed by front_covered. Preserve at least one such witness.
            for pt, n in witness_samples:
                radius = cfg.exposed_overhang_cover_mm if exposed_mode else cfg.load_flank_cover_mm
                local = {id(c) for i in tree.query_ball_point(pt,radius)
                         if (c := routed_selected[i]).normal @ n > .8
                         and abs((c.point-pt) @ n) < .48}
                if local:
                    coverage.append(local)
        for c in routed_selected:
            if c.role not in ("thin_edge", "overhang"):
                continue
            radius = cfg.thin_edge_spacing_mm if c.role == "thin_edge" else cfg.visible_overhang_spacing_mm
            coverage.append({id(other) for i in tree.query_ball_point(c.point, radius)
                             if (other := routed_selected[i]).normal @ c.normal >= .55 and
                             (other is c or (c.comp_key and birth_branch.get(c.comp_key) is not None
                              and birth_branch.get(c.comp_key) == birth_branch.get(other.comp_key)
                              and abs((other.point-c.point) @ c.normal) < .45))})
        removed = _prune_redundant(routed_selected, checks, cfg, coverage)
        routed_selected = [c for c in routed_selected if id(c) not in removed]
        specs = [c.spec for c in routed_selected if c.spec]
        role_counts = dict.fromkeys(role_counts, 0)
        for c in routed_selected:
            role_counts[c.role] += 1
        for status in ("direct", "elbow"):
            route_counts[status] = sum(c.route_status == status for c in routed_selected)
    t_route = time.time()

    # Stage 6: Planar non-crossing Warren truss bracing + independent Truss Audit!
    owners = [c for c in routed_selected if c.spec]
    truss_braces, truss_audit = _generate_truss_braces(
        specs, engine, stack, plate_z, cfg, owners=owners, bridges=mini_bridges)
    arms = arm_audit(specs, owners, truss_audit["effective_free_height_mm"], cfg)
    all_braces = truss_braces + [part for b in mini_bridges for part in
                                  (b.pieces if isinstance(b,BentBridge) else (b,))]

    # Stage 7: Mandatory Post-Routing Final Island Coverage Audit!
    # Verify EVERY SINGLE detected island actually received a routed support on its component.
    confirmed_footprints = {}
    invalid_footprints = set(inboard_checks)
    confirmed_apex = {}
    invalid_apex = set(apex_checks)
    if inboard_checks or apex_checks:
        final_index = SupportIndex()
        for i,sp in enumerate(specs):
            final_index.put(i,members(sp))
        for i,b in enumerate(mini_bridges,1):
            final_index.put(-i,_bridge_members(b))
        for i,(c,sp) in enumerate(zip(owners,specs)):
            if c.apex is not None:
                seed,local,original = apex_checks[c.island_id]
                # The immutable route includes the bend, knee, taper and foot.
                # Rebuild from the original birth, including the shell, label
                # and first model section, without using candidate caches.
                args = (engine,surfaces,stack,bed,seed,face_at(seed.point,seed.normal),eff_print_layer,cfg)
                site = (next((x for x in ApexSite.sites(*args) if np.array_equal(x.p,c.point)),None)
                        if v074 else ApexSite.create(*args))
                if (site is not None and sp == original == c.spec and apex_eligible(c)
                        and c.comp_key == seed.comp_key and c.tip_diam == 2*sp.tip_radius
                        and c.penetration_mm == sp.penetration_mm
                        and np.array_equal(c.point,site.p)
                        and root_clear(c,c.point,c.tip_diam)
                        and not final_index.conflicts(members(sp),skip=i)
                        and _checked_path(engine,sp,np.asarray(c.apex.axis),local,True)
                        and safe_apex_cap(site,sp) == c.apex):
                    invalid_apex.discard(c.island_id)
                    confirmed_apex[c.island_id] = dict(island_id=c.island_id,**vars(c.apex))
                else:
                    c.route_status = "invalid_apex_contact"
                continue
            if c.footprint is None:
                continue
            patch,face,local,original = inboard_checks[c.island_id]
            if (sp != original or sp != c.spec or not root_clear(c,c.point,c.tip_diam)
                    or final_index.conflicts(members(sp),skip=i)
                    or not _checked_path(engine,sp,c.normal,local,True)
                    or verify_contact(c.point,c.normal)[0] != "VISIBLE"):
                c.footprint = None
                continue
            result = patch.prove(c.point,c.normal,face,c.footprint.migration_mm,
                                 sp,on_birth_branch(c,c.point))
            if result is None or result != c.footprint:
                c.footprint = None
                continue
            invalid_footprints.discard(c.island_id)
            confirmed_footprints[c.island_id] = dict(
                island_id=c.island_id, xyz=c.point.tolist(), diameter=c.tip_diam,
                penetration_mm=c.penetration_mm, **vars(result))
    routed_by_comp: dict[tuple[int, int], list[SupportCandidate]] = {}
    for rc in routed_selected:
        if rc.comp_key is not None:
            routed_by_comp.setdefault(rc.comp_key, []).append(rc)

    if mini_bridges:
        plate_chain()
    seeds = {c.island_id: c for c in refined}
    contacts_by_birth = {}
    for c in routed_selected:
        key = birth_branch.get(exact_key(c.point))
        if key is not None:
            contacts_by_birth.setdefault(key, []).append(c)
    for window in ring_windows:
        seed = seeds[window["island"]]
        contacts = [seed] if seed.spec or seed.bridge else []
        contacts.extend(c for c in contacts_by_birth.get(seed.comp_key, ())
                        if c is not seed and c.point[2] >= seed.birth_z - 1e-6)
        def birth_delta(c):
            return round(max(0., float(c.point[2]) - seed.birth_z), 6)
        first = min(contacts, key=birth_delta, default=None)
        window.update(
            min_any_anchor_dz=birth_delta(first) if first else None,
            min_plate_anchor_dz=min((birth_delta(c) for c in contacts if c.spec), default=None),
            first_anchor_kind=("plate" if first.spec else "mini_bridge") if first else None,
            bridge_verified=seed.bridge_verified,
        )

    anchored_plate = 0
    anchored_bridge = 0
    anchored_neighbor = 0
    unanchored: list[dict[str, Any]] = []

    local_verified = []
    first_plane_links = {}
    verified_keys = plate_chain() if cfg.adaptive else set()
    for isl in islands:
        if isl.island_id in skipped:
            continue
        mode = island_anchor_mode.get(isl.island_id)
        if isl.island_id in invalid_apex:
            island_anchor_mode[isl.island_id] = "unanchored"
            unanchored.append(dict(island_id=isl.island_id, source=isl.source,
                                   xyz=isl.point.tolist(),area_mm2=isl.area_mm2,
                                   reason="invalid_apex_contact"))
            continue
        if isl.island_id in invalid_footprints:
            island_anchor_mode[isl.island_id] = "unanchored"
            unanchored.append(dict(island_id=isl.island_id,source=isl.source,
                                   xyz=isl.point.tolist(),area_mm2=isl.area_mm2,
                                   reason="invalid_birth_footprint"))
            continue
        if mode == "plate_direct":
            continue
        if mode == "plate":
            anchored_plate += 1
            continue
        if mode == "mini_bridge" and seeds[isl.island_id].bridge_verified:
            anchored_bridge += 1
            continue
        covered_by_nb = any(
            not rc.apex and (rc.spec or rc.bridge_verified) and
            _birth_match(stack, isl.comp_key, isl.point, rc.point, eff_print_layer)
            for rc in routed_by_comp.get(isl.comp_key, ())
        )
        if cfg.adaptive and not covered_by_nb and not mode and not protected(isl.point):
            covered_by_nb = any((rc.spec or (epic74 and rc.bridge_verified and id(rc) in certified))
                                    and not rc.apex and adaptive.local_neighbor(engine, isl.point, rc.point, eff_print_layer)
                                for rc in routed_selected)
            if epic74 and not covered_by_nb:
                link = first_layer_parent(engine,stack,bed,eff_print_layer,isl,verified_keys)
                if link:
                    first_plane_links[isl.island_id] = link
                    covered_by_nb = True
            if not covered_by_nb and isl.source == "mesh_minima":
                covered_by_nb = adaptive.connected_host(engine,stack,isl.point,verified_keys,eff_print_layer)
            if covered_by_nb:
                local_verified.append(isl.island_id)
        if covered_by_nb:
            anchored_neighbor += 1
            island_anchor_mode[isl.island_id] = "neighbor"
        else:
            island_anchor_mode[isl.island_id] = "unanchored"
            unanchored.append({
                "island_id": isl.island_id,
                "source": isl.source,
                "xyz": [round(float(x), 3) for x in isl.point],
                "area_mm2": isl.area_mm2,
                **failures.get(isl.island_id, {}),
                "reason": ("unverified_mini_bridge" if mode == "mini_bridge" else
                           failures.get(isl.island_id, {}).get("reason",
                           "no_collision_free_plate_or_mini_bridge_route")),
            })

    carrying_audit = dict(self_carrying_candidates=len(candidates),
                          self_carrying_skipped=len(skipped), self_carrying_details=carrying)
    records = [dict(island_id=isl.island_id, source=isl.source, comp_key=isl.comp_key,
                    birth_origin=isl.point.tolist(),
                    mode="self_carrying" if isl.island_id in skipped else island_anchor_mode[isl.island_id])
               for isl in islands]
    if cfg.enable_sloped_birth_inboard:
        for record in records:
            if record["island_id"] in confirmed_footprints:
                record["footprint_evidence"] = confirmed_footprints[record["island_id"]]
    if cfg.enable_apex_seated_contact:
        for record in records:
            if record["island_id"] in confirmed_apex:
                record["apex_evidence"] = confirmed_apex[record["island_id"]]
    island_audit = {
        "anchors": records,
        **_island_changes(records, baseline_island_audit),
        **carrying_audit,
        "print_layer_mm": eff_print_layer,
        "slice_dz_mm": round(eff_dz, 4),
        "slice_pixel_mm": round(eff_px, 4),
        "filtered_texture_bumps": filtered,
        "filtered_texture_count": sum(filtered.values()),
        "raster_islands": len(births),
        "fine_mesh_minima_added": fine_added,
        "total_islands": len(islands),
        "anchored_to_plate": anchored_plate,
        "anchored_mini_bridge": anchored_bridge,
        "anchored_by_neighbor_same_comp": anchored_neighbor,
        "unanchored_count": len(unanchored),
        "passed": len(unanchored) == 0,
        "unanchored_islands": unanchored,
    }

    tip_diams = [c.tip_diam for c in routed_selected]
    if cfg.enable_tiered_clearance:
        for pin in routed_selected:
            if pin.bridge:
                role_counts[pin.role] -= 1
        tip_diams = [c.tip_diam for c in routed_selected if c.spec]
    total_contact_area = sum(math.pi * (d * 0.5) ** 2 for d in tip_diams)
    if apex_checks or certified:
        total_contact_area = sum(effective_contact_area(c) for c in routed_selected if c.spec)
    diam_hist: dict[str, int] = {}
    for d in tip_diams:
        k = f"{d:.2f}"
        diam_hist[k] = diam_hist.get(k, 0) + 1

    lengths = [SupportPath.resolve(sp).length for sp in specs]
    counts = Counter(c.surface for c in routed_selected)
    errors,warnings = [],[]
    if cfg.enable_plate_geometry:
        island_audit["anchored_direct_to_plate"] = len(direct)
        island_audit["plate_contact_mm2"] = sum(c.plate_area for c in direct.values())
        if cfg.on_plate and not direct:
            errors.append("missing_plate_contact")
    if cfg.enable_plate_geometry and not all(foundation_clear(engine, sp) for sp in specs):
        errors.append("foundation_collision")
    if arms["arm_overreach_count"] or arms["arm_low_angle_count"]:
        errors.append("arm_geometry")
    if arms["arm_over_10mm_count"]:
        errors.append("arm_over_10mm")
    if any(a["length"] > cfg.arm_review_length_mm for a in arms["arm_exceptions"]):
        warnings.append("long_arm")
    if arms["unbraced_long_arm_count"]:
        warnings.append("unbraced_long_arm")
    if truss_audit["orphan_rescue_failed"]:
        warnings.append("orphan_rescue_failed")
    if truss_audit["support_interference_count"]:
        errors.append("support_interference")
    if truss_audit["empty_topology_edges"]:
        errors.append("empty_topology_edges")
    if truss_audit["max_effective_free_height_mm"] >= 35:
        errors.append("unsupported_free_span")
    elif truss_audit["max_effective_free_height_mm"] >= 15:
        warnings.append("long_free_span")
    if truss_audit["high_risk_pillars"]:
        warnings.append("high_free_slenderness")
    overlong = sum(x>2.2 for x in lengths)
    if overlong:
        errors.append("overlong_sub1")
    if truss_audit["xy_edge_crossings"] or truss_audit["pillar_interferences"]:
        errors.append("truss_collision")
    if unanchored:
        errors.append("unanchored_islands")
    if invalid_footprints:
        errors.append("invalid_birth_footprint")
    if invalid_apex:
        errors.append("invalid_apex_contact")
    if any((w["min_plate_anchor_dz"] is None and not w["bridge_verified"]) or
           (w["min_plate_anchor_dz"] is not None and w["min_plate_anchor_dz"] > .12)
           for w in ring_windows):
        errors.append("critical_birth_late_plate")
    if any(r["early"]<3 and max(r["early_area"],r["trigger_area"])>=4 for r in ring_windows):
        errors.append("critical_birth_coverage")
    if any(r["early"]<3 or r["quadrants"]<3 for r in ring_windows):
        warnings.append("sparse_birth_ring")
    if rollbacks:
        warnings.append("upgrade_collision_rolled_back")
    if remaining:
        warnings.append("unresolved_stability")
    if rod_gaps:
        warnings.append("rod_gaps")
    if cfg.enable_sole_budget and counts["SOLE"]>cfg.sole_budget:
        warnings.append("sole_budget_exceeded_by_birth_or_capacity")
    visible_heavy = sum(int(c.surface=="VISIBLE" and c.tip_diam>=cfg.heavy_tip_diam) for c in routed_selected)
    if visible_heavy:
        warnings.append("visible_heavy")
    visible = [c for c in routed_selected if c.surface == "VISIBLE"]
    exceptions = [dict(island_id=c.island_id, role=c.role, reason=_visible_exception(c),
                       tip_diam=c.tip_diam, xyz=c.point.tolist())
                  for c in visible if _visible_exception(c) and c.tip_diam > cfg.visible_max_tip_diam]
    violations = sum(c.tip_diam >= .28 and not _visible_exception(c)
                     and id(c) not in certified for c in visible)
    if violations:
        errors.append("visible_secondary_or_heavy")
    min_gap = min((_root_gap(c.point, c.tip_diam, other) for c in visible
                   for other in routed_selected if c is not other), default=None)
    if any(c.bridge and not c.bridge_verified for c in routed_selected):
        errors.append("unverified_mini_bridge")
    if epic74:
        # Evaluate the two endpoint policies separately, including hidden
        # bridge feet. Never apply the miniature exception to two plate pins.
        if any(not bridges.root_pair_clear(c,other,cfg) for j,c in enumerate(routed_selected)
               for other in routed_selected[:j] if c.bridge or other.bridge
               or c.surface=="VISIBLE" or other.surface=="VISIBLE"):
            errors.append("visible_root_clearance")
    elif min_gap is not None and min_gap < cfg.visible_min_root_clearance_mm:
        errors.append("visible_root_clearance")
    if blade_deferred or (blade_births and (len(blade_births) >= cfg.blade_max_auto_births
                                           or blade_count >= cfg.blade_max_total_aux)):
        warnings.append("blade_budget")
    if any(w["early"] < (2 if w["mode"] == "V" else 1) for w in blade_births):
        warnings.append("blade_coverage")
    guards = [c for c in routed_selected if c.role == "blade_birth"]
    blade_cross = sum(not on_birth_branch(seeds[c.island_id], c.point) for c in guards)
    blade_protected = sum(c.surface == "PROTECTED" for c in guards)
    if blade_cross or blade_protected:
        errors.append("blade_contact")
    blade_gap = min((_root_gap(c.point, c.tip_diam, other) for c in guards
                     for other in routed_selected if other is not c), default=None)
    if blade_gap is not None and blade_gap < cfg.visible_min_root_clearance_mm:
        errors.append("blade_root_clearance")
    rescues = [dict(island_id=c.island_id, rescue_depth_limit=c.rescue_depth_limit,
                    penetration_mm=c.penetration_mm) for c in refined if c.rescue_depth_limit is not None]
    extra = {}
    if cfg.enable_tiered_clearance:
        gaps, bends, caps = [], [], []
        epic_bridge_gaps = []
        violations_by_pin = []
        bound = math.inf
        for c in routed_selected:
            explicit = epic74 and isinstance(c.bridge,BentBridge) and cfg.explicit_epic_bridges
            if id(c) in certified:
                original,area = certified[id(c)]
                if original != (c.spec or c.bridge) or area <= 0:
                    errors.append("changed_contact_geometry")
            if c.spec:
                sp = c.spec
                if cfg.adaptive and c.surface != "VISIBLE":
                    allowed_d = cfg.heavy_tip_diam if heavy_site(c) else cfg.secondary_diam
                    if epic74 and id(c) in certified:
                        allowed_d = .30
                    if (c.surface == "PROTECTED" or 2*sp.tip_radius > allowed_d+1e-7
                            or sp.penetration_mm > _surface_depth(c,cfg)+1e-7):
                        violations_by_pin.append(dict(role=c.role,xyz=list(map(float,sp.contact_xyz)),
                            diameter=2*sp.tip_radius,depth=sp.penetration_mm,surface=c.surface))
                path = SupportPath.resolve(sp)
                bends.append(standoff_bend_angle_deg(sp.contact_xyz, sp.standoff_xyz, sp.knee_xyz))
                cones = [(sp.contact_xyz, path.tip_end, sp.tip_radius, path.neck)]
                normals = [np.asarray(c.apex.axis) if c.apex else c.normal]
            else:
                cones = tuple(bridges.end_views(c.bridge)) if explicit else _bridge_cones(c.bridge)
                normals = [c.normal, np.asarray(c.bridge_normal)]
                if explicit:
                    lo,hi = 0.,.25
                    for _ in range(15):
                        mid = .5*(lo+hi)
                        if bridges.clear_bridge(engine,c.bridge,normals,c.penetration_mm,mid,mid):
                            lo = mid
                        else:
                            hi = mid
                    epic_bridge_gaps.append(lo)
                    if not bridges.clear_bridge(engine,c.bridge,normals,c.penetration_mm,
                                                cfg.epic_bridge_gap_mm,cfg.epic_bridge_gap_mm):
                        errors.append("epic_bridge_clearance")
            for (a, b, ra, rb), normal in zip(cones, normals):
                # Only refine the running minimum. Each cone still gets an
                # independent red-line test, including both ends of a bridge.
                if explicit:
                    pass  # Both ends and the middle were measured as one connected solid.
                elif gaps and cone_clear(engine, a, b, ra, rb, bound):
                    gaps.append(bound)
                else:
                    measured = cone_clearance(engine, a, b, ra, rb)
                    gaps.append(measured)
                    bound = max(.14, measured)
                if epic74 or c.surface == "VISIBLE" or c.bridge:
                    caps.append(max_cap_penetration_mm(ra, c.penetration_mm, np.subtract(b,a), normal))
                    if cfg.adaptive:
                        diameter, depth, limit = adaptive.policy(c,cfg)
                        if epic74:
                            diameter = .30 if id(c) in certified else .22
                            depth = min(.026,cfg.visible_depth_override if cfg.visible_depth_override is not None else .026)
                            limit = cfg.visible_max_cap_depth_mm
                        if c.apex is not None:
                            diameter,depth = .16,min(.026,.08*c.apex.solid_length_mm)
                        if 2*ra > diameter+1e-7 or caps[-1] > limit+1e-7 or c.penetration_mm > depth+1e-7:
                            violations_by_pin.append(dict(role=c.role,xyz=list(map(float,a)),
                                diameter=2*ra,cap=caps[-1],limits=[diameter,depth,limit]))
        margins = []
        remaining = []
        target = getattr(cfg,"capacity_target",1.)
        if local_coverage:
            # Recompute active shares from the actually exported set, including
            # any retroactive pins and excluding every pruned or unverified route.
            checks = [(info,list(active.values()),shares)
                      for key,info,active,shares in _load_layers(comps,live_contacts(),cfg)
                      if key in critical_keys or info.area_mm2>=3 or active]
            final_windows = []
            fronts_report = front_audit.report(routed_selected)
            if v075:
                fronts_report["samples"] = [
                    dict(xyz=pt.tolist(), component=k, branch=load_branch[k],
                         covered=bool(front_audit.witnesses(pt,n,k,routed_selected)),
                         **front_log.get((tuple(pt),k),{"decision":"existing_witness"}))
                    for pt,n,k in front_audit.samples]
            if fronts_report["uncovered_count"]:
                warnings.append("unresolved_front_span")
        for info, active, shares in checks:
            cap, moment, _ = _load_margins(info, [c for c in active if id(c) not in removed], cfg, shares)
            margins.append((cap, moment))
            if local_coverage:
                key = info.layer_idx,info.label_id
                if v075:
                    row = branch_details[load_branch[key]]
                    if cap < row.get("final_min_margin", math.inf):
                        row.update(final_min_margin=cap,final_worst=key)
                drop = window_at(key,active,shares)
                if drop:
                    final_windows.append(dict(component=key,capacity_margin=cap,**drop))
            if cap < target or moment < 1:
                remaining.append(dict(component=(info.layer_idx, info.label_id),
                                      capacity=cap < target, eccentricity=moment < 1,
                                      capacity_margin=cap, moment_margin=moment if math.isfinite(moment) else None))
        if remaining and "unresolved_stability" not in warnings:
            warnings.append("unresolved_stability")
        if not remaining and "unresolved_stability" in warnings:
            warnings.remove("unresolved_stability")
        if cfg.adaptive:
            for w in ring_windows:
                seed = seeds[w["island"]]
                if not seed.critical_birth:
                    continue
                pins = [p for p in routed_selected if p.island_id==seed.island_id and
                        (p.spec or p.bridge_verified) and p.role in ("island","birth_ring")]
                early_pins = [p for p in pins if p.point[2]-seed.birth_z <= 33*eff_print_layer]
                area = lambda group: sum(effective_contact_area(p) for p in group)
                effective = sum(effective_contact_area(p)*_capacity_weight(p) for p in early_pins)
                lag = w["min_plate_anchor_dz"]
                margin = effective/max(_required_capacity(w["early_area"],cfg),1e-9)
                w.update(terminal=seed.terminal_birth, effective_margin=margin, early_tip_area=area(early_pins),
                         total_tip_area=area(pins),effective_area=effective,
                         contacts=[dict(d=p.tip_diam,depth=p.penetration_mm,surface=p.surface,
                                    dz=float(p.point[2]-seed.birth_z),weight=_capacity_weight(p)) for p in pins],
                         passed=bool(lag is not None and lag<=.03 and w["quadrants"]>=3
                         and len(early_pins)>=4 and area(early_pins)>=.17 and area(pins)>=.21
                         and margin>=.75))
                if (not w["passed"] or margin < 1 or lag > .020) and "critical_birth_review" not in warnings:
                    warnings.append("critical_birth_review")
            if violations_by_pin:
                errors.append("contact_policy")
        wrist_audit = []
        for c in refined:
            if c.wrist:
                window = next((w for w in ring_windows if w["island"] == c.island_id), {})
                ok = bool(c.spec and c.tip_diam == .28 and window.get("early", 0) >= 4
                          and window.get("quadrants", 0) >= 3)
                if cfg.adaptive:
                    ok = bool(c.spec and window.get("passed"))
                wrist_audit.append(dict(island=c.island_id, passed=ok, tip_diam=c.tip_diam if c.spec else None))
        if skipped:
            final_chain = plate_chain()
            if v074:
                final_margins = host_margins({candidates[k]["host_key"] for k in skipped})
                if any(host_veto(candidates[k],final_chain,final_margins,skipped_thickness[k],cfg)
                       for k in skipped):
                    errors.append("unstable_self_carrying_host")
            if any(candidates[k]["host_key"] not in final_chain for k in skipped):
                errors.append("lost_self_carrying_host")
        if any(not w["passed"] for w in wrist_audit):
            errors.append("wrist_anchor")
        if rod_gaps:
            errors.append("rod_gaps")
        if any(not w["covered"] or (w["mode"] == "V" and any(
                dz > limit for dz, limit in zip(sorted(a["actual_dz"] for a in w["aux"]), (.40, .45))))
                for w in blade_births):
            errors.append("blade_birth_coverage")
        if any(row["max_gap_mm"] > cfg.blade_seam_max_gap_mm for row in seam_audit):
            errors.append("blade_seam_gap")
        extra = dict(wrist_anchors=wrist_audit, blade_seam_tracks=seam_audit,
                     min_tip_clearance_mm=min(gaps+epic_bridge_gaps, default=None),
                     tip_clearance_lt_010_count=sum(g < .10 for g in gaps),
                     tip_clearance_lt_014_count=sum(g < .14 for g in gaps),
                     max_standoff_bend_deg=max(bends, default=0.),
                     standoff_bend_gt_50_count=sum(b > 50 for b in bends),
                     max_visible_cap_depth_mm=max(caps, default=None),
                     visible_cap_depth_gt_025_count=sum(d > .025 for d in caps),
                     visible_diam_gt_018_non_exception_count=sum(
                         c.tip_diam > .18 and not ((c.rod and c.tip_diam == .24)
                         or (c.wrist and c.tip_diam == .28)) for c in visible),
                     blade_seam_count=role_counts.get("blade_seam", 0),
                     pruned_redundant_count=len(removed),
                     hidden_heavy_anchor_count=sum(1 for c in routed_selected if heavy_site(c) and c.tip_diam >= .40),
                     min_capacity_margin=min((a for a, b in margins), default=None),
                     min_moment_margin=min((b for a, b in margins if math.isfinite(b)), default=None))
        for k in ("tip_clearance_lt_010_count", "tip_clearance_lt_014_count", "standoff_bend_gt_50_count",
                  "visible_cap_depth_gt_025_count", "visible_diam_gt_018_non_exception_count"):
            if extra[k] and not (cfg.adaptive and k.startswith("visible_")):
                errors.append(k)
        if cfg.adaptive:
            extra.update(policy_violations=violations_by_pin, verified_neighbors=local_verified,
                         contact_policy_counts=dict(Counter(
                             "apex" if c.apex else "bridge" if c.bridge else c.surface if c.surface != "VISIBLE" else
                             "terminal" if c.terminal_birth else "critical_birth" if c.critical_birth else
                             "load_critical" if c.load_critical else "ordinary" for c in routed_selected)),
                         bridge_rejects=dict(bridge_stats), anchor_bins_mm=buckets)
    if cfg.enable_branch_reinforcement:
        extra.update(load_windows=load_audit, load_anchor_ids=[
            i for i,c in enumerate(owners) if c.load_critical])
    if local_coverage:
        extra.update(front_coverage=fronts_report,capacity_target=cfg.capacity_target,
                     window_triggers=window_triggers,remaining_supply_drops=final_windows)
        if final_windows:
            warnings.append("branch_supply_drop")
    if v075:
        for rec in records:
            ident = rec["island_id"]
            detail = island_trials.setdefault(ident,{})
            detail["mode"] = rec["mode"]
            detail["component"] = rec["comp_key"]
            pin = seeds.get(ident)
            if pin is not None and (pin.spec or pin.bridge):
                detail.update(xyz=pin.point.tolist(),diameter=pin.tip_diam,
                              depth=pin.penetration_mm,early_bearing_area=effective_contact_area(pin),
                              mature_bearing_area=effective_contact_area(pin,math.inf))
        for key,row in branch_details.items():
            row["relay_attempts"] = relay_attempts[key]
        if any("weak_fallback" in item for item in island_trials.values()):
            warnings.append("weak_birth_fallback")
        extra.update(island_diagnostics=island_trials,branch_diagnostics=list(branch_details.values()))
    if v074:
        extra["repaired_birth_pairs"] = repaired_pairs
    if epic74:
        extra.update(first_plane_links=first_plane_links, min_epic_bridge_clearance_mm=min(epic_bridge_gaps,default=None),
                     epic_bridge_gap_limit_mm=cfg.epic_bridge_gap_mm,
                     bridge_top_diameter_hist_mm=dict(Counter(f"{2*c.bridge.radius:.2f}"
                         for c in routed_selected if c.bridge and c.bridge_verified)),
                     bridge_foot_diameter_hist_mm=dict(Counter(f"{2*c.bridge.radius2:.2f}"
                         for c in routed_selected if c.bridge and c.bridge_verified)),
                     epic_bridge_clearance_lt_010_count=sum(g < .10 for g in epic_bridge_gaps),
                     epic_bridge_clearance_lt_014_count=sum(g < .14 for g in epic_bridge_gaps),
                     epic_certified_contacts=[dict(role=c.role,xyz=c.point.tolist(),diameter=c.tip_diam,
                     area_mm2=certified[id(c)][1],pieces=len(c.bridge.pieces) if c.bridge else 0)
                     for c in routed_selected if id(c) in certified])
    if cfg.enable_plate_geometry:
        extra.update(plate_context=vars(bed), epic=cfg.epic, on_plate=cfg.on_plate)
    if cfg.enable_sloped_birth_inboard:
        extra.update(sloped_birth_inboard=list(confirmed_footprints.values()),
                     invalid_birth_footprints=sorted(invalid_footprints))
    if cfg.enable_apex_seated_contact:
        extra.update(apex_contacts=list(confirmed_apex.values()), invalid_apex_contacts=sorted(invalid_apex),
                     apex_rejections={i:dict(counts) for i,counts in apex_attempts.items()})
    if cfg.enable_micro_rescue:
        extra.update(route_rejections=dict(detailed_rejects),
                     micro_rescues=[dict(island_id=c.island_id, diameter=c.tip_diam,
                                         penetration=c.penetration_mm) for c in owners if c.micro])
    engineering = dict(status="FAIL" if errors else "REVIEW" if warnings else "PASS",
        **arms, **truss_audit, **extra,
        mini_bridge_count=len(mini_bridges), contact_count_including_bridges=len(routed_selected),
        blade_birth_count=len(blade_births), blade_aux_count=blade_count, blade_births=blade_births,
        blade_deferred_islands=blade_deferred, blade_min_root_gap_mm=blade_gap,
        blade_first_aux_dz=min((w["first_aux_dz"] for w in blade_births if w["aux"]), default=None),
        blade_bilateral_coverage=all(w["covered"] for w in blade_births if w["mode"] == "V"),
        blade_visible_max_tip_diam=max((c.tip_diam for c in guards), default=None),
        blade_cross_merge_count=blade_cross, blade_protected_contact_count=blade_protected,
        protected_roi_new_contacts=sum(protected(c.point) for c in routed_selected),
        unverified_mini_bridge_count=sum(c.bridge is not None and not c.bridge_verified for c in routed_selected),
        reject_arm_angle=arm_rejects["reject_arm_angle"], reject_arm_xy=arm_rejects["reject_arm_xy"],
        **carrying_audit, visible_secondary_or_heavy_count=violations, visible_exceptions=exceptions,
        min_visible_root_gap_mm=min_gap, shallow_birth_rescues=rescues,
        errors=errors,warnings=warnings,max_sub1_length_mm=max(lengths,default=0.),
        overlong_tip_count=overlong,post_upgrade_collision_count=rollbacks,
        upgrade_rollbacks=rollbacks,surface_role_counts=dict(counts),
        thin_edge_count=role_counts["thin_edge"],sole_support_count=counts["SOLE"],
        birth_ring_count=role_counts.get("birth_ring",0),birth_windows=ring_windows,
        visible_heavy_anchor_count=visible_heavy,visible_depth_override=cfg.visible_depth_override)
    t_end = time.time()
    report: dict[str, Any] = {
        "generator_version": cfg.generator_version,
        "engineering_audit": engineering,
        "tier": cfg.name,
        "tip_mode": tip_mode,
        "doglegs": sum(int(sp.standoff_xyz is not None and np.linalg.norm(np.cross(
            np.subtract(sp.standoff_xyz,sp.contact_xyz),np.subtract(sp.knee_xyz,sp.contact_xyz)))>1e-7)
            for sp in specs),
        "segmented_paths": sum(SupportPath.resolve(sp).arm_start is not None for sp in specs),
        "withdrawn_thin_edges": withdrawn,
        "rod_gaps": rod_gaps,
        "triangles": int(len(triangles)),
        "plate_z": round(float(plate_z), 4),
        "model_z_range": [round(engine.z_min, 3), round(engine.z_max, 3)],
        "layers_sliced": n_layers,
        "island_births_detected": len(islands),
        "total_supports": len(specs),
        "mini_support_bridges": len(mini_bridges),
        "total_truss_braces": len(truss_braces),
        "total_braces": len(all_braces),
        "brace_per_support": round(len(truss_braces) / max(1, len(specs)), 2),
        "role_counts": role_counts,
        "route_counts": route_counts,
        "island_audit": island_audit,
        "truss_audit": truss_audit,
        "stability_checks": {
            "unresolved": remaining,
            "capacity_triggers": capacity_triggers,
            "eccentricity_triggers": eccentricity_triggers,
            "reinforcements_added": stability_added,
        },
        "tip_diameter_hist_mm": dict(sorted(diam_hist.items())),
        "total_contact_area_mm2": round(total_contact_area, 3),
        "timing_sec": {
            "self_carrying": round(evaluation_time, 4),
            "engine_build": round(t_engine - t0, 2),
            "layer_slice_and_minima": round(t_slice - t_engine, 2),
            "select_and_audit": round(t_select - t_slice, 2),
            "routing": round(t_route - t_select, 2),
            "truss_and_final_audit": round(t_end - t_route, 2),
            "total": round(t_end - t0, 2),
        },
    }
    return specs, all_braces, report
