"""Local two-phase checks for raster births that quickly join an older host."""
from __future__ import annotations

import math
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree

PX = .025
EPS = 1e-8
CONNECT = np.ones((3, 3), dtype=bool)


def _quick_merges(stack):
    """One reverse pass. Each birth then needs one lookup, independent of mesh size."""
    comps = stack["components"]
    children = stack["_children"]
    merges = {}
    for key in reversed(comps):  # inserted in layer order by analyze_layer_stack
        child = children.get(key, ())
        if len(child) != 1 or comps[key].area_mm2 > .30 + EPS:
            continue
        nxt = child[0]
        parents = comps[nxt].parent_keys
        if len(parents) > 1:
            host = max((p for p in parents if p != key), key=lambda p: comps[p].area_mm2)
            merges[key] = (nxt, host)
        elif nxt in merges:
            merges[key] = merges[nxt]
        if key in merges and comps[merges[key][0]].z - comps[key].z > .35 + EPS:
            del merges[key]
    return merges


def _single_label(labels, mask):
    hits = np.unique(labels[mask])
    hits = hits[hits > 0]
    return int(hits[0]) if len(hits) == 1 else 0


def _match_host(stack, key, origin, mask):
    # Require a majority of the local host pixels on the actual coarse parent.
    y, x = np.nonzero(mask)
    xy = ((origin - stack["origin_xy"]) + (np.column_stack((x, y)) + .5)*PX)
    x, y = np.floor(xy / stack["pixel_mm"]).astype(int).T
    labels = stack["layer_labels"][key[0]]
    valid = (x >= 0) & (x < labels.shape[1]) & (y >= 0) & (y < labels.shape[0])
    return np.count_nonzero(labels[y[valid], x[valid]] == key[1]) > len(x)/2


def _older_host(stack, z, origin, mask):
    li = int(np.searchsorted(stack["zs"], z)) - 1
    if li < 0:
        return None
    y, x = np.nonzero(mask)
    xy = origin + (np.column_stack((x, y))+.5)*PX
    x, y = np.floor((xy-stack["origin_xy"])/stack["pixel_mm"]).astype(int).T
    labels = stack["layer_labels"][li]
    ok = (x >= 0) & (x < labels.shape[1]) & (y >= 0) & (y < labels.shape[0])
    counts = np.bincount(labels[y[ok], x[ok]].astype(int))
    if len(counts) <= 1 or max(counts[1:]) <= len(x)/2:
        return None
    return li, int(np.argmax(counts[1:])+1)


def _window_faces(engine, isl, width, dz):
    origin = isl.point[:2] - width/2
    # Keep full horizontal scanlines for even-odd parity, but query only this
    # window's Y strip and short Z interval once, via the existing grid.
    faces = np.unique(engine._segment_candidates(
        np.array([engine.bbox_min[0], origin[1], isl.z - 4*dz]),
        np.array([engine.bbox_max[0], origin[1]+width, isl.z + .35 + dz])))
    return faces[(engine.tri_min[faces, 1] <= origin[1]+width) &
                 (engine.tri_max[faces, 1] >= origin[1])]


def _phase(engine, stack, isl, host_key, cfg, dz, phase, width, faces):
    n = round(width / PX)
    origin = isl.point[:2] - width/2

    def labels_at(i):
        z = isl.z + (i + phase)*dz + (2e-3 if (i == 0 and phase == 0.0) else EPS)
        mask = engine.rasterize_slice(z, origin, PX, n, n, face_ids=faces)
        return ndimage.label(mask, CONNECT)[0]

    history = []
    footprints = []
    peak = 0.
    overlap = 1.
    limit = min(cfg.self_carrying_max_layers, math.floor((cfg.self_carrying_max_dz_mm+EPS)/dz))
    for i in range(limit+1):
        labels = labels_at(i)
        if i:
            cid = _single_label(labels, previous)
        else:
            cid = int(labels[n//2, n//2])
            if not cid:
                # Curved sculpted peaks can sit 1-2 fine pixels off isl.point (0.7*v + 0.3*centroid).
                c0 = n // 2
                box5 = labels[max(0, c0 - 2):min(n, c0 + 3), max(0, c0 - 2):min(n, c0 + 3)]
                nz = np.unique(box5[box5 > 0])
                if len(nz) == 1:
                    cid = int(nz[0])
                elif len(nz) > 1:
                    cid = int(min(nz, key=lambda lb: int(np.count_nonzero(labels == lb))))
        if not cid:
            return {"reason": "disconnected"}
        patch = labels == cid
        if i:
            # No dilation for either inter-layer tracking or merge detection.
            common = np.count_nonzero(previous & patch)
            overlap = min(overlap, common/previous.sum())
            parents = np.unique(history[-1][patch & ~previous])
            parents = parents[parents > 0]
            if len(parents):
                host = history[-1] == max(parents, key=lambda p: np.count_nonzero(history[-1] == p))
                host_area = float(host.sum()*PX**2)
                result = dict(independent_layers=i, merge_dz=round(i*dz, 8),
                              max_pre_merge_area=round(peak, 8), host_area=round(host_area, 8),
                              min_overlap_ratio=float(overlap))
                required = max(cfg.self_carrying_min_host_area_mm2, peak*cfg.self_carrying_min_host_ratio)
                if host_area + EPS < required:
                    return dict(result, reason="small_host")
                # Follow the same host back through four *pre-birth* print layers.
                if overlap + EPS < cfg.self_carrying_min_overlap_ratio:
                    return dict(result, reason="overlap")
                if host_key is not None and not _match_host(stack, host_key, origin, host):
                    return dict(result, reason="host_mismatch")
                last_host = None
                overhang = 0.
                for j in range(i-1, -5, -1):
                    if j < i-1:
                        older = history[j] if j >= 0 else labels_at(j)
                        # Pick dominant pre-existing parent (>=70% of host pixels) so an unrelated
                        # tiny rivet merging into the same 15 mm^2 torso 2 layers earlier does not
                        # falsely disqualify a genuinely older massive body!
                        vals, cnts = np.unique(older[host], return_counts=True)
                        nz = vals > 0
                        vals, cnts = vals[nz], cnts[nz]
                        if not len(vals):
                            return dict(result, reason="host_age_or_ambiguity")
                        best_i = int(np.argmax(cnts))
                        if cnts[best_i] < 0.70 * int(np.count_nonzero(host)):
                            return dict(result, reason="host_age_or_ambiguity")
                        parent = int(vals[best_i])
                        host = older == parent
                    if j == -1 and host_key is None:
                        host_key = _older_host(stack, isl.z, origin, host)
                        if host_key is None:
                            return dict(result, reason="host_mismatch")
                    if j >= 0:
                        if host.sum()*PX**2 + EPS < required:
                            return dict(result, reason="small_host")
                        # Reuse the field along straight walls. For a moving host,
                        # compare each independent patch to the host at its own Z.
                        if last_host is None or not np.array_equal(host, last_host):
                            distances = ndimage.distance_transform_edt(~host)
                            last_host = host
                        overhang = max(overhang, float(distances[footprints[j]].max()*PX))
                result["overhang_xy"] = round(overhang, 8)
                if overhang > cfg.self_carrying_max_overhang_xy_mm + EPS:
                    return dict(result, reason="overhang")
                if cfg.enable_fine_minima_self_carrying:
                    # Relative pixel coordinates survive changes of window size.
                    result["birth_pixels"] = set(map(tuple, np.argwhere(footprints[0])-n//2))
                    result["host_key"] = host_key
                return dict(result, reason="eligible")
        if patch[[0, -1]].any() or patch[:, [0, -1]].any():
            return {"reason": "clipped"}
        if i == 0 and cfg.enable_fine_minima_self_carrying and isl.source != "raster":
            if np.any(labels_at(-1)[patch]):
                return {"reason": "preexisting"}
        peak = max(peak, float(patch.sum()*PX**2))
        if peak > cfg.self_carrying_max_area_mm2 + EPS:
            return {"reason": "area"}
        footprints.append(patch)
        previous = patch
        history.append(labels)
    return {"reason": "late_merge"}


def _guard_clusters(details):
    """Single-link groups on the same host, including chains spanning >0.8 mm."""
    eligible = [d for d in details if d["reason"] == "eligible"]
    if len(eligible) < 2:
        return
    xy = np.array([d["xyz"][:2] for d in eligible])
    adj = [set() for _ in eligible]
    for i, j in cKDTree(xy).query_pairs(.50 + EPS):
        a, b = eligible[i], eligible[j]
        if a["host_root"] == b["host_root"] and abs(a["xyz"][2]-b["xyz"][2]) <= .09 + EPS:
            adj[i].add(j)
            adj[j].add(i)
    seen = set()
    for i in range(len(adj)):
        if i in seen or not adj[i]:
            continue
        group, todo = set(), {i}
        while todo:
            j = todo.pop()
            group.add(j)
            todo.update(adj[j] - group)
        seen.update(group)
        area = sum(eligible[j]["max_pre_merge_area"] for j in group)
        # Measure along the adjacency chain, including bends around corners.
        if area <= .25 + EPS:
            index = {j: k for k, j in enumerate(sorted(group))}
            graph = np.zeros((len(group), len(group)))
            for j in group:
                for k in adj[j]:
                    graph[index[j], index[k]] = max(EPS, math.dist(xy[j], xy[k]))
            if shortest_path(graph, directed=False).max() <= .80 + EPS:
                continue
        rep = max(group, key=lambda j: (eligible[j]["max_pre_merge_area"], -j))
        eligible[rep]["reason"] = "cluster_anchor"
        for j in group:
            eligible[j]["representative"] = eligible[rep]["island_id"]


def evaluate_self_carrying(engine, stack, islands, cfg, print_layer_mm):
    if not (cfg.enable_self_carrying_shadow or cfg.enable_self_carrying_filter):
        return []
    comps = stack["components"]
    if "_children" not in stack:
        children = stack["_children"] = {}
        for key, info in comps.items():
            for p in info.parent_keys:
                children.setdefault(p, []).append(key)
    merges = _quick_merges(stack)
    details = []
    roots = {}
    for key, info in comps.items():
        if info.parent_keys:
            parent = max(info.parent_keys, key=lambda p: comps[p].area_mm2)
            roots[key] = roots[parent]
        else:
            roots[key] = key
    for isl in islands:
        if isl.source == "raster":
            if isl.comp_key not in merges:
                continue
            _, host = merges[isl.comp_key]
        elif cfg.enable_fine_minima_self_carrying and isl.source in ("mesh_minima", "fine_mesh_minima"):
            host = None  # A coarse nearest label cannot prove a fine independent birth.
        else:
            continue
        phases = []
        windows = {}
        for phase in (0., .5):
            for width in ((3., 6., 9.) if cfg.enable_fine_minima_self_carrying else (3., 6.)):
                if width not in windows:
                    windows[width] = _window_faces(engine, isl, width, print_layer_mm)
                result = _phase(engine, stack, isl, host, cfg, print_layer_mm, phase, width, windows[width])
                if result["reason"] not in ("small_host", "clipped", "host_mismatch"):
                    break
            phases.append(dict(result, phase=phase, window_mm=width))
        reason = next((p["reason"] for p in phases if p["reason"] != "eligible"), "eligible")
        footprints = [p.pop("birth_pixels", set()) for p in phases]
        if cfg.enable_fine_minima_self_carrying and reason == "eligible":
            host = phases[0].get("host_key")
            if host not in roots or host != phases[1].get("host_key"):
                reason = "host_mismatch"
            elif not footprints[0].intersection(footprints[1]):
                reason = "branch_mismatch"
        details.append(dict(island_id=isl.island_id, xyz=isl.point.tolist(), host_key=host,
                            host_root=roots.get(host), phases=phases, reason=reason, skipped=False,
                            max_pre_merge_area=max(p.get("max_pre_merge_area", 0.) for p in phases)))
    _guard_clusters(details)
    return details


def host_veto(detail, verified, margins, thickness, cfg):
    # An early merge supplies no independent reaction until the host is anchored.
    key = detail["host_key"]
    if key not in verified:
        return "unverified_host"
    cap,moment = margins.get(key,(0.,0.))
    if cap < cfg.capacity_target or moment < 1.:
        return "unstable_host"
    span = max((p.get("overhang_xy",0.) for p in detail["phases"]),default=0.)
    if thickness is None or span > .75*thickness:
        return "slender_tip"
    return None
