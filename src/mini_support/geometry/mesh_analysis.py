"""Deterministic mesh geometry probes for Task 2 baseline analysis.

Provides fast NumPy-accelerated:
1. Local ray thickness (inward -normal ray-triangle hit distance via XY-binned acceleration).
2. Exact horizontal cross-section area at z0 / +0.5 / +1.5 / +3.0 mm (Green's theorem
   on triangle-plane intersection segments, plus connected-component loop tracking around
   each anchor!).
3. Nearest-neighbor spacing metrics (global and thin-edge filtered).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


class MeshQueryEngine:
    """Lightweight XY-grid accelerated ray-caster and Z-slicer over a single scene mesh."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, grid_res: int = 32) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        tris = self.vertices[self.faces]  # (F, 3, 3)
        self.v0 = tris[:, 0, :]
        self.e1 = tris[:, 1, :] - self.v0
        self.e2 = tris[:, 2, :] - self.v0
        self.tri_min = tris.min(axis=1)
        self.tri_max = tris.max(axis=1)
        self.z_min = float(self.tri_min[:, 2].min())
        self.z_max = float(self.tri_max[:, 2].max())
        self.xy_min = self.tri_min[:, :2].min(axis=0)
        self.xy_max = self.tri_max[:, :2].max(axis=0)
        self.grid_res = max(4, grid_res)
        span = np.maximum(self.xy_max - self.xy_min, 1e-6)
        self.cell_size = span / self.grid_res
        self._build_xy_grid()
        # Sort by tri_min z for fast horizontal slicing.
        self._z_order = np.argsort(self.tri_min[:, 2])
        self._z_min_sorted = self.tri_min[self._z_order, 2]
        self._z_max_sorted = self.tri_max[self._z_order, 2]
        # Simple running prefix max of z_max for exact early stop on slice queries.
        self._z_max_prefix = np.maximum.accumulate(self._z_max_sorted)

    def _build_xy_grid(self) -> None:
        n = self.grid_res
        # Store triangle indices inside each XY cell using vectorized coordinate bounds.
        ix0 = np.clip(
            np.floor((self.tri_min[:, 0] - self.xy_min[0]) / self.cell_size[0]).astype(np.int32),
            0, n - 1,
        )
        ix1 = np.clip(
            np.floor((self.tri_max[:, 0] - self.xy_min[0]) / self.cell_size[0]).astype(np.int32),
            0, n - 1,
        )
        iy0 = np.clip(
            np.floor((self.tri_min[:, 1] - self.xy_min[1]) / self.cell_size[1]).astype(np.int32),
            0, n - 1,
        )
        iy1 = np.clip(
            np.floor((self.tri_max[:, 1] - self.xy_min[1]) / self.cell_size[1]).astype(np.int32),
            0, n - 1,
        )
        # Only triangles spanning small cell counts go directly into cells; large triangles
        # (rare) go into an overflow array checked alongside the cell list.
        buckets: list[list[int]] = [[] for _ in range(n * n)]
        overflow: list[int] = []
        small_mask = ((ix1 - ix0 + 1) * (iy1 - iy0 + 1)) <= 16
        small_ids = np.nonzero(small_mask)[0]
        big_ids = np.nonzero(~small_mask)[0]
        overflow.extend(big_ids.tolist())
        for tid in small_ids.tolist():
            x0, x1, y0, y1 = int(ix0[tid]), int(ix1[tid]), int(iy0[tid]), int(iy1[tid])
            for iy in range(y0, y1 + 1):
                base = iy * n
                for ix in range(x0, x1 + 1):
                    buckets[base + ix].append(tid)
        self._buckets = [np.asarray(b, dtype=np.int32) for b in buckets]
        self._overflow = np.asarray(overflow, dtype=np.int32)

    def _ray_candidates_along_segment(
        self, origin: np.ndarray, direction: np.ndarray, max_dist: float
    ) -> np.ndarray:
        end = origin + direction * max_dist
        n = self.grid_res
        p0 = np.minimum(origin[:2], end[:2])
        p1 = np.maximum(origin[:2], end[:2])
        ix0 = int(np.clip(math.floor((p0[0] - self.xy_min[0]) / self.cell_size[0]), 0, n - 1))
        ix1 = int(np.clip(math.floor((p1[0] - self.xy_min[0]) / self.cell_size[0]), 0, n - 1))
        iy0 = int(np.clip(math.floor((p0[1] - self.xy_min[1]) / self.cell_size[1]), 0, n - 1))
        iy1 = int(np.clip(math.floor((p1[1] - self.xy_min[1]) / self.cell_size[1]), 0, n - 1))
        parts = [self._overflow] if len(self._overflow) else []
        for iy in range(iy0, iy1 + 1):
            base = iy * n
            for ix in range(ix0, ix1 + 1):
                b = self._buckets[base + ix]
                if len(b):
                    parts.append(b)
        if not parts:
            return np.empty(0, dtype=np.int32)
        cands = np.unique(np.concatenate(parts))
        # Quick Z-band filter too.
        z0 = min(float(origin[2]), float(end[2]))
        z1 = max(float(origin[2]), float(end[2]))
        mask = (self.tri_max[cands, 2] >= z0) & (self.tri_min[cands, 2] <= z1)
        return cands[mask]

    def ray_thickness(
        self,
        origin: np.ndarray,
        inward_dir: np.ndarray,
        *,
        t_min: float = 0.03,
        max_dist: float = 25.0,
    ) -> float | None:
        """Cast ray from ``origin`` along ``inward_dir`` (normalized) and return first hit distance.

        Starts slightly past ``t_min`` to avoid self-intersection with the entry triangle
        when the support tip sits right on (or slightly penetrates) the mesh surface.
        """
        d = np.asarray(inward_dir, dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            return None
        d = d / norm
        o = np.asarray(origin, dtype=np.float64)
        cands = self._ray_candidates_along_segment(o, d, max_dist)
        if len(cands) == 0:
            return None

        # Vectorized Moller-Trumbore intersection.
        v0 = self.v0[cands]
        e1 = self.e1[cands]
        e2 = self.e2[cands]
        pvec = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        valid = np.abs(det) > 1e-9
        if not np.any(valid):
            return None
        inv_det = 1.0 / det[valid]
        v0 = v0[valid]
        e1 = e1[valid]
        e2 = e2[valid]
        pvec = pvec[valid]
        tvec = o - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        mask = (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not np.any(mask):
            return None
        tvec = tvec[mask]
        e1 = e1[mask]
        e2 = e2[mask]
        inv_det = inv_det[mask]
        u = u[mask]
        qvec = np.cross(tvec, e1)
        v = np.einsum("j,ij->i", d, qvec) * inv_det
        mask2 = (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
        if not np.any(mask2):
            return None
        t = np.einsum("ij,ij->i", e2[mask2], qvec[mask2]) * inv_det[mask2]
        hits = t[(t > t_min) & (t <= max_dist)]
        if len(hits) == 0:
            return None
        return float(hits.min())

    def _slice_segments(self, z: float) -> tuple[np.ndarray, np.ndarray]:
        """Return oriented 2D segments (p0 [M,2], p1 [M,2]) at horizontal plane Z=z."""
        right = int(np.searchsorted(self._z_min_sorted, z, side="right"))
        if right == 0:
            return np.empty((0, 2)), np.empty((0, 2))
        left = int(np.searchsorted(self._z_max_prefix[:right], z, side="left"))
        sub = self._z_order[left:right]
        sub = sub[self._z_max_sorted[left:right] >= z]
        if len(sub) == 0:
            return np.empty((0, 2)), np.empty((0, 2))

        tris = self.vertices[self.faces[sub]]  # (K, 3, 3)
        zs = tris[:, :, 2] - z
        # Avoid exact vertex hits by shifting tiny epsilon away from 0.
        zs = np.where(np.abs(zs) < 1e-9, 1e-9, zs)
        above = zs > 0.0
        n_above = above.sum(axis=1)
        keep = (n_above == 1) | (n_above == 2)
        if not np.any(keep):
            return np.empty((0, 2)), np.empty((0, 2))
        tris = tris[keep]
        zs = zs[keep]
        above = above[keep]
        n_above = n_above[keep]

        # Canonicalize: vertex a is the lone vertex on its side of the plane.
        lone_is_above = n_above == 1
        lone_idx = np.where(lone_is_above, np.argmax(above, axis=1), np.argmax(~above, axis=1))
        idx_b = (lone_idx + 1) % 3
        idx_c = (lone_idx + 2) % 3
        ar = np.arange(len(tris))
        a = tris[ar, lone_idx]
        b = tris[ar, idx_b]
        c = tris[ar, idx_c]
        za = zs[ar, lone_idx]
        zb = zs[ar, idx_b]
        zc = zs[ar, idx_c]

        tb = za / (za - zb)
        tc = za / (za - zc)
        pb = a[:, :2] + tb[:, None] * (b[:, :2] - a[:, :2])
        pc = a[:, :2] + tc[:, None] * (c[:, :2] - a[:, :2])

        # Preserve CCW outer / CW hole orientation from face winding:
        # When lone vertex is ABOVE, (pb -> pc) matches right-hand rule around +Z inside!
        # Verify: normal = (b-a) x (c-a). If lone is above, flipping swaps start/end.
        p0 = np.where(lone_is_above[:, None], pb, pc)
        p1 = np.where(lone_is_above[:, None], pc, pb)
        return p0, p1

    def slice_area(self, z: float) -> float:
        """Exact total cross-section area (mm^2) of closed mesh at plane Z=z."""
        p0, p1 = self._slice_segments(z)
        if len(p0) == 0:
            return 0.0
        cross = p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1]
        return abs(0.5 * float(cross.sum()))

    def slice_area_and_local_component(
        self,
        z: float,
        xy: tuple[float, float],
        *,
        search_radius: float = 2.0,
        snap_tol: float = 1e-3,
    ) -> tuple[float, float]:
        """Return ``(total_slice_area_mm2, local_component_area_mm2)``.

        Local component area sums the signed areas of stitched closed loops whose
        bounding box lies within ``search_radius`` of ``xy`` (or encloses ``xy``).
        """
        p0, p1 = self._slice_segments(z)
        if len(p0) == 0:
            return 0.0, 0.0
        total_area = abs(0.5 * float((p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1]).sum()))

        # Fast spatial union-find on snapped vertices to isolate connected loops.
        inv = 1.0 / snap_tol
        q0 = np.round(p0 * inv).astype(np.int64)
        q1 = np.round(p1 * inv).astype(np.int64)
        n_seg = len(p0)
        parent = list(range(n_seg))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        vert_owner: dict[tuple[int, int], int] = {}
        for i in range(n_seg):
            k0 = (int(q0[i, 0]), int(q0[i, 1]))
            k1 = (int(q1[i, 0]), int(q1[i, 1]))
            prev0 = vert_owner.get(k0)
            if prev0 is not None:
                union(i, prev0)
            else:
                vert_owner[k0] = i
            prev1 = vert_owner.get(k1)
            if prev1 is not None:
                union(i, prev1)
            else:
                vert_owner[k1] = i

        comp_area: dict[int, float] = {}
        comp_bbox: dict[int, list[float]] = {}
        cross_arr = 0.5 * (p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1])
        for i in range(n_seg):
            r = find(i)
            comp_area[r] = comp_area.get(r, 0.0) + float(cross_arr[i])
            x0, y0 = float(p0[i, 0]), float(p0[i, 1])
            x1, y1 = float(p1[i, 0]), float(p1[i, 1])
            mnx, mxx = (x0, x1) if x0 < x1 else (x1, x0)
            mny, mxy = (y0, y1) if y0 < y1 else (y1, y0)
            bb = comp_bbox.get(r)
            if bb is None:
                comp_bbox[r] = [mnx, mny, mxx, mxy]
            else:
                if mnx < bb[0]: bb[0] = mnx
                if mny < bb[1]: bb[1] = mny
                if mxx > bb[2]: bb[2] = mxx
                if mxy > bb[3]: bb[3] = mxy

        qx, qy = xy
        # Compute exact minimum point-to-segment distance per loop + odd-even point-in-loop.
        vx = p1[:, 0] - p0[:, 0]
        vy = p1[:, 1] - p0[:, 1]
        len2 = vx * vx + vy * vy
        t_proj = np.where(len2 > 1e-18, ((qx - p0[:, 0]) * vx + (qy - p0[:, 1]) * vy) / np.where(len2 > 1e-18, len2, 1.0), 0.0)
        t_proj = np.clip(t_proj, 0.0, 1.0)
        cx = p0[:, 0] + t_proj * vx
        cy = p0[:, 1] + t_proj * vy
        seg_dist = np.hypot(qx - cx, qy - cy)

        # Horizontal ray to +X crossing test per segment for odd-even parity per loop.
        y0 = p0[:, 1]
        y1 = p1[:, 1]
        crosses = ((y0 > qy) != (y1 > qy)) & (
            qx < p0[:, 0] + (qy - y0) * (p1[:, 0] - p0[:, 0]) / np.where(np.abs(y1 - y0) > 1e-18, y1 - y0, 1.0)
        )

        comp_min_dist: dict[int, float] = {}
        comp_cross: dict[int, int] = {}
        for i in range(n_seg):
            r = find(i)
            d = float(seg_dist[i])
            prev_d = comp_min_dist.get(r)
            if prev_d is None or d < prev_d:
                comp_min_dist[r] = d
            if crosses[i]:
                comp_cross[r] = comp_cross.get(r, 0) + 1

        # Prefer the smallest enclosing loop; otherwise the nearest loop within search_radius.
        enclosing: list[tuple[float, int]] = []
        nearby: list[tuple[float, float, int]] = []
        for r, signed_a in comp_area.items():
            a = abs(signed_a)
            if a < 1e-5:
                continue
            d = comp_min_dist[r]
            if (comp_cross.get(r, 0) % 2) == 1:
                enclosing.append((a, r))
            elif d <= search_radius:
                nearby.append((d, a, r))
        if enclosing:
            enclosing.sort(key=lambda item: item[0])
            best_area = enclosing[0][0]
        elif nearby:
            nearby.sort(key=lambda item: (item[0], item[1]))
            best_area = nearby[0][1]
        else:
            best_area = 0.0
        return total_area, best_area


def nearest_neighbor_distances(points_xyz: np.ndarray) -> np.ndarray:
    """Return distance to nearest other point for each row (exact O(N^2) for N<=2000)."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return np.empty(0, dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(d2, np.inf)
    return np.sqrt(d2.min(axis=1))


def quantile_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "min": None, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "p95": None, "max": None, "mean": None}
    q = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        "n": int(len(arr)),
        "min": round(float(arr.min()), 4),
        "p10": round(float(q[0]), 4),
        "p25": round(float(q[1]), 4),
        "p50": round(float(q[2]), 4),
        "p75": round(float(q[3]), 4),
        "p90": round(float(q[4]), 4),
        "p95": round(float(q[5]), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
    }
