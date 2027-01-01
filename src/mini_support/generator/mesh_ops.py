"""Fast triangle-soup ray-caster and layer-by-layer connected-component slicer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import ndimage


def max_cap_penetration_mm(tip_radius, center_depth, axis_unit, normal_unit):
    """Deepest point of a flat circular cap relative to the local tangent plane."""
    axis, normal = np.asarray(axis_unit), np.asarray(normal_unit)
    den = float(np.linalg.norm(axis)*np.linalg.norm(normal))
    if den < 1e-12 or not math.isfinite(den):
        raise ValueError("Invalid cap axis or surface normal")
    dot = float(axis @ normal) / den
    return float(center_depth + tip_radius * math.sqrt(max(0., 1.-dot**2)))


def clip_polygon(polygon, normal, limit):
    """Clip a convex polygon in 3D to normal @ x <= limit."""
    d = polygon @ normal - limit
    keep = d <= 0.
    if keep.all():
        return polygon
    if not keep.any():
        return polygon[:0]
    out = []
    for i, p in enumerate(polygon):
        if keep[i] != keep[i-1]:
            out.append(p + (polygon[i-1]-p)*(d[i]/(d[i]-d[i-1])))
        if keep[i]:
            out.append(p)
    return np.asarray(out)


def polygon_area(points):
    if len(points) < 3:
        return 0.
    relative = points[1:]-points[0]
    return float(.5*np.linalg.norm(np.cross(relative[:-1], relative[1:]).sum(0)))


def frustum_intersections(engine, mesh):
    """Intersect real model triangles with the writer's closed float32 tip.

    Use both halves of each triangulated side as half-spaces. This takes
    the conservative inner envelope even for slightly nonplanar quad faces.
    """
    lo, hi = mesh.min((0,1)), mesh.max((0,1))
    ids = np.unique(engine._segment_candidates(lo,hi))
    ids = ids[((engine.tri_min[ids] <= hi) & (engine.tri_max[ids] >= lo)).all(1)]
    normals = np.cross(mesh[:,1]-mesh[:,0], mesh[:,2]-mesh[:,0])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    normals *= np.sign(((mesh[:,0]-mesh.mean((0,1)))*normals).sum(1))[:,None]
    bounds = (normals*mesh[:,0]).sum(1)
    polygons = {}
    for start in range(0,len(ids),256):
        faces = ids[start:start+256]
        dist = engine.tris[faces] @ normals.T - bounds
        for j in np.flatnonzero((dist.min(1) <= 0).all(1)):
            face = int(faces[j])
            poly = engine.tris[face]
            for k in np.flatnonzero(dist[j].max(0) > 0):
                poly = clip_polygon(poly,normals[k],bounds[k])
                if len(poly) < 3:
                    break
            if polygon_area(poly) > 1e-12:
                polygons[face] = poly
    return polygons, normals, bounds


def cone_clear(engine, a, b, ra, rb, gap, contact=None, *, rejects=None):
    """Apply the radial allowance after 0.35 mm. Only the root may touch its own skin."""
    a, b = np.asarray(a), np.asarray(b)
    length = math.dist(a, b)
    if length <= .35:
        return False
    trim = .35/length
    mid, radius = a+(b-a)*trim, ra+(rb-ra)*trim
    if not engine.envelope_clear(mid, b, radius+gap, rb+gap):
        if rejects is not None:
            rejects["distal_cone"] += 1
        return False
    if contact is None:
        return True
    ok = engine.envelope_clear(a, mid, ra, radius, contact=contact)
    if not ok and rejects is not None:
        rejects["root_cone"] += 1
    return ok


def cone_clearance(engine, a, b, ra, rb):
    """Conservative radial clearance lower bound in mm, resolved to 0.0001 mm."""
    lo, hi = 0., .25
    while cone_clear(engine, a, b, ra, rb, hi):
        lo, hi = hi, 2*hi
        if hi > 64:
            return lo
    for _ in range(15):
        mid = (lo+hi)/2
        if cone_clear(engine, a, b, ra, rb, mid):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass
class ComponentSliceInfo:
    layer_idx: int
    label_id: int
    z: float
    area_mm2: float
    centroid_xy: tuple[float, float]
    bbox_xy: tuple[float, float, float, float]
    parent_keys: tuple[tuple[int, int], ...]  # overlapping (layer-1, label) keys
    is_island_birth: bool


class TriangleSoupEngine:
    """Accelerated ray-caster & 2D rasterized layer slicer operating directly on (F, 3, 3) triangles."""

    def __init__(self, triangles: np.ndarray, grid_res: int = 32) -> None:
        tris = np.asarray(triangles, dtype=np.float64)
        if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
            raise ValueError("Expected non-empty (F, 3, 3) triangles array")
        self.tris = tris
        self.v0 = tris[:, 0, :]
        self.e1 = tris[:, 1, :] - self.v0
        self.e2 = tris[:, 2, :] - self.v0
        raw_n = np.cross(self.e1, self.e2)
        norms = np.linalg.norm(raw_n, axis=1)
        valid = norms > 1e-12
        self.tri_areas = 0.5 * norms
        self.tri_normals = np.zeros_like(raw_n)
        self.tri_normals[valid] = raw_n[valid] / norms[valid, None]
        self.tri_centroids = tris.mean(axis=1)

        self.tri_min = tris.min(axis=1)
        self.tri_max = tris.max(axis=1)
        self.bbox_min = self.tri_min.min(axis=0)
        self.bbox_max = self.tri_max.max(axis=0)
        self.z_min = float(self.bbox_min[2])
        self.z_max = float(self.bbox_max[2])

        self.grid_res = max(6, grid_res)
        span = np.maximum(self.bbox_max[:2] - self.bbox_min[:2], 1e-6)
        self.cell_size = span / self.grid_res
        self._build_xy_grid()

        self._z_order = np.argsort(self.tri_min[:, 2])
        self._z_min_sorted = self.tri_min[self._z_order, 2]
        self._z_max_sorted = self.tri_max[self._z_order, 2]
        self._z_max_prefix = np.maximum.accumulate(self._z_max_sorted)

    def _build_xy_grid(self) -> None:
        n = self.grid_res
        ix0 = np.clip(
            np.floor((self.tri_min[:, 0] - self.bbox_min[0]) / self.cell_size[0]).astype(np.int32),
            0, n - 1,
        )
        ix1 = np.clip(
            np.floor((self.tri_max[:, 0] - self.bbox_min[0]) / self.cell_size[0]).astype(np.int32),
            0, n - 1,
        )
        iy0 = np.clip(
            np.floor((self.tri_min[:, 1] - self.bbox_min[1]) / self.cell_size[1]).astype(np.int32),
            0, n - 1,
        )
        iy1 = np.clip(
            np.floor((self.tri_max[:, 1] - self.bbox_min[1]) / self.cell_size[1]).astype(np.int32),
            0, n - 1,
        )
        buckets: list[list[int]] = [[] for _ in range(n * n)]
        overflow: list[int] = []
        small_mask = ((ix1 - ix0 + 1) * (iy1 - iy0 + 1)) <= 16
        overflow.extend(np.nonzero(~small_mask)[0].tolist())
        # Vectorized fast binning for 1-cell triangles (usually >85% of micro-tris!)
        one_cell = (ix0 == ix1) & (iy0 == iy1)
        one_ids = np.nonzero(one_cell)[0]
        cell_flat = iy0[one_ids] * n + ix0[one_ids]
        order = np.argsort(cell_flat)
        sorted_cells = cell_flat[order]
        sorted_ids = one_ids[order]
        uniq, starts, counts = np.unique(sorted_cells, return_index=True, return_counts=True)
        for u, s, c in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
            buckets[u].extend(sorted_ids[s : s + c].tolist())

        multi_small = np.nonzero(small_mask & (~one_cell))[0]
        for tid in multi_small.tolist():
            x0, x1, y0, y1 = int(ix0[tid]), int(ix1[tid]), int(iy0[tid]), int(iy1[tid])
            for iy in range(y0, y1 + 1):
                base = iy * n
                for ix in range(x0, x1 + 1):
                    buckets[base + ix].append(tid)

        self._buckets = [np.asarray(b, dtype=np.int32) for b in buckets]
        self._overflow = np.asarray(overflow, dtype=np.int32)

    def _segment_candidates(
        self, p0: np.ndarray, p1: np.ndarray, pad_xy: float = 0.0
    ) -> np.ndarray:
        n = self.grid_res
        lo = np.minimum(p0[:2], p1[:2]) - pad_xy
        hi = np.maximum(p0[:2], p1[:2]) + pad_xy
        if hi[0] < self.bbox_min[0] or lo[0] > self.bbox_max[0] or hi[1] < self.bbox_min[1] or lo[1] > self.bbox_max[1]:
            return np.empty(0, dtype=np.int32)
        ix0 = int(np.clip(math.floor((lo[0] - self.bbox_min[0]) / self.cell_size[0]), 0, n - 1))
        ix1 = int(np.clip(math.floor((hi[0] - self.bbox_min[0]) / self.cell_size[0]), 0, n - 1))
        iy0 = int(np.clip(math.floor((lo[1] - self.bbox_min[1]) / self.cell_size[1]), 0, n - 1))
        iy1 = int(np.clip(math.floor((hi[1] - self.bbox_min[1]) / self.cell_size[1]), 0, n - 1))
        parts = [self._overflow] if len(self._overflow) else []
        for iy in range(iy0, iy1 + 1):
            base = iy * n
            for ix in range(ix0, ix1 + 1):
                b = self._buckets[base + ix]
                if len(b):
                    parts.append(b)
        if not parts:
            return np.empty(0, dtype=np.int32)
        raw = parts[0] if len(parts) == 1 else np.concatenate(parts)
        z0 = min(float(p0[2]), float(p1[2]))
        z1 = max(float(p0[2]), float(p1[2]))
        mask = (self.tri_max[raw, 2] >= z0) & (self.tri_min[raw, 2] <= z1)
        return raw[mask]

    def ray_first_hit(self, origin, direction, *, t_min=0.04, max_dist=25.0) -> float | None:
        hit = self.ray_hit_face(origin, direction, t_min=t_min, max_dist=max_dist)
        return None if hit is None else hit[0]

    def ray_hit_face(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        *,
        t_min: float = 0.04,
        max_dist: float = 25.0,
    ) -> tuple[float, int] | None:
        d = np.asarray(direction, dtype=np.float64)
        nrm = float(np.linalg.norm(d))
        if nrm < 1e-9:
            return None
        d = d / nrm
        o = np.asarray(origin, dtype=np.float64)
        cands = self._segment_candidates(o, o + d * max_dist)
        if len(cands) == 0:
            return None
        v0 = self.v0[cands]
        e1 = self.e1[cands]
        e2 = self.e2[cands]
        pvec = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        valid = np.abs(det) > 1e-9
        if not np.any(valid):
            return None
        inv_det = 1.0 / det[valid]
        v0, e1, e2, pvec = v0[valid], e1[valid], e2[valid], pvec[valid]
        tvec = o - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        m1 = (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not np.any(m1):
            return None
        tvec, e1, e2, inv_det, u = tvec[m1], e1[m1], e2[m1], inv_det[m1], u[m1]
        qvec = np.cross(tvec, e1)
        v = np.einsum("j,ij->i", d, qvec) * inv_det
        m2 = (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
        if not np.any(m2):
            return None
        t = np.einsum("ij,ij->i", e2[m2], qvec[m2]) * inv_det[m2]
        valid_hits = (t > t_min) & (t <= max_dist)
        if not valid_hits.any():
            return None
        idx = int(np.argmin(np.where(valid_hits, t, np.inf)))
        return float(t[idx]), int(cands[valid][m1][m2][idx])

    def effective_thickness(
        self, point: np.ndarray, outward_normal: np.ndarray, *, max_dist: float = 25.0
    ) -> float | None:
        inward = -np.asarray(outward_normal, dtype=np.float64)
        t1 = self.ray_first_hit(point, inward, t_min=0.05, max_dist=max_dist)
        t2 = self.ray_first_hit(point, np.array([0.0, 0.0, 1.0]), t_min=0.05, max_dist=max_dist)
        vals = [t for t in (t1, t2) if t is not None]
        return min(vals) if vals else None

    def micro_thickness(self, point, normal, limit=.12):
        """Short opposed chords, including sub-0.005 mm opposing skins."""
        normal = np.asarray(normal, float)
        tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        directions = [-normal]
        for axis in (tangent, np.cross(normal, tangent)):
            directions.extend(-.8660254*normal + sign*.5*axis for sign in (-1,1))
        depths = []
        for d in directions:
            hit = self.ray_hit_face(point, d, t_min=.0001, max_dist=limit+1e-8)
            if hit and self.tri_normals[hit[1]] @ normal < -.50 and self.tri_normals[hit[1]] @ d > 0:
                depths.append(hit[0])
        return min(depths, default=None)

    def safe_micro_cap(self, point, normal, radius, depth, axis, face, surface_map,
                       *, max_departure_deg=10.):
        """Bound intrusion by opposing chords and a connected incident skin.

        Reserve the nominal contact disk along the surface normal, then
        check the actual tilted cap. The first 0.35 mm of actual taper is
        checked independently by cone_clear.
        """
        axis = np.asarray(axis, float)
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        limit = min(max_departure_deg,20.) if radius<=.08 and depth<=.012 else 10.
        if not np.isfinite(axis).all() or axis @ normal < math.cos(math.radians(limit))-1e-10:
            return False
        penetration = max_cap_penetration_mm(radius, depth, axis, normal)
        if face is None or depth <= 0 or penetration > .028:
            return False
        chord = self.micro_thickness(point, normal, limit=max(.12, penetration*2))
        if chord is not None and depth+.002 >= chord:
            return False
        entered = point-normal*depth
        a = entered-axis*.002
        b = entered+axis*radius
        ids = np.unique(self._segment_candidates(point-radius-.01, point+radius+.01))
        skin = self._contact_patch(ids, point, normal, radius)
        # A shared vertex or spatial coincidence alone never authorizes a
        # second shell. Use the same weld IDs as the surface classifier.
        if surface_map is not None and surface_map.shell_id is not None:
            shell = surface_map.shell_id
            skin &= shell[ids] == shell[face]
            skin &= surface_map.labels[ids] != "PROTECTED"
        if face not in ids[skin]:
            return False
        # A tilted cap can tuck one rim under a neighbouring wall. The
        # nominal root footprint must fit even then. Only reserve the
        # penetration band here, not the whole outward taper.
        exempt = ids[skin]
        if not self.envelope_clear(entered-normal*.002, point+normal*.002,
                                   radius, radius, exempt=exempt):
            return False
        return self.envelope_clear(a, b, radius, radius, exempt=exempt)

    def micro_axes(self, point, normal, radius, depth, face, surfaces):
        """Find short outward exits, bounded by the same ten-degree cap policy."""
        chord = self.micro_thickness(point, normal)
        if chord is not None and depth+.002 >= chord:
            return
        if self.safe_micro_cap(point, normal, radius, depth, normal, face, surfaces):
            yield normal
        u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        u /= np.linalg.norm(u)
        v = np.cross(normal,u)
        for angle in np.deg2rad((9.8,5.)):
            for theta in np.arange(8)*np.pi/4:
                d = normal*np.cos(angle)+(u*np.cos(theta)+v*np.sin(theta))*np.sin(angle)
                if d[2] <= -.14 and self.safe_micro_cap(point,normal,radius,depth,d,face,surfaces):
                    yield d

    def thin_edge_class(self, point, normal, *, blade_branch=False):
        """Probe oblique exits and transverse widening behind a free edge."""
        normal = np.asarray(normal)
        hit = self.ray_hit_face(point, -normal, t_min=.012, max_dist=1.25)
        tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        tangent /= np.linalg.norm(tangent)
        across = np.cross(normal, tangent)
        if hit and hit[0] <= .85:
            # A single short chord can also be a corner of a bulky relief.
            opposed = self.tri_normals[hit[1]] @ normal < -.65
            evidence = 0
            for axis in (tangent, across):
                for sign in (-1, 1):
                    ray = -.8660254*normal + sign*.5*axis
                    h = self.ray_hit_face(point, ray, t_min=.012, max_dist=1.02)
                    if h and self.tri_normals[h[1]] @ normal < -.55:
                        evidence += 1
                if evidence >= (2 if opposed else 3):
                    return "sheet"
        if blade_branch:
            return "wedge"
        if hit and hit[0] < .75:
            return "relief"
        # A narrow transverse chord must widen gradually and persist along the ridge.
        for u, v in ((tangent, across), (across, tangent)):
            widths = []
            for depth in (.22, .68):
                center = point - normal*depth
                chord = [self.ray_first_hit(center, sign*u, t_min=.003, max_dist=.85)
                         for sign in (-1, 1)]
                if None in chord:
                    break
                widths.append(sum(chord))
            if (len(widths) == 2 and widths[0] < .55 and widths[0]+.06 < widths[1] <= 1.05
                    and all(self.ray_first_hit(center, sign*v, t_min=.003, max_dist=.65) is None
                            for sign in (-1, 1))):
                return "wedge"
        return "relief"

    def _contact_patch(self, ids, point, normal, radius):
        """Only exempt the connected skin incident to the penetration root."""
        rel = self.tris[ids] - point
        normals = self.tri_normals[ids]
        eligible = ((normals @ normal >= -.5) & ((rel @ normal).max(1) <= .012))
        # Exact distance to the triangle, including projections inside huge CAD facets.
        edges = np.roll(rel, -1, axis=1) - rel
        t = np.clip(-(rel*edges).sum(2) / np.maximum((edges*edges).sum(2), 1e-18), 0, 1)
        dist2 = ((rel + edges*t[..., None])**2).sum(2).min(1)
        inside = (np.cross(edges, -rel)*normals[:, None]).sum(2).min(1) >= -1e-10
        dist2[inside] = ((rel[inside, 0]*normals[inside]).sum(1))**2
        skin = eligible & (dist2 <= 1e-10)
        coplanar = (normals @ normal > 1-1e-8) & (abs(rel @ normal).max(1) <= 1e-6)
        pending = eligible & ~skin & (coplanar | (dist2 <= (radius + .012)**2))
        if skin.any() and pending.any():
            # Flood through shared mesh edges only. A parallel, disconnected shell
            # behind the tangent plane must still participate in the collision test.
            vertices = self.tris[ids].view(np.dtype("V24")).reshape(-1, 3)
            frontier = skin
            known = set()
            while frontier.any() and pending.any():
                known.update(vertices[frontier].ravel().tolist())
                indices = np.flatnonzero(pending)
                linked = [i for i, row in zip(indices, vertices[indices].tolist())
                          if sum(v in known for v in row) >= 2]
                frontier = np.zeros_like(skin)
                frontier[linked] = True
                skin |= frontier
                pending &= ~frontier
        return skin

    def envelope_clear(self, a, b, ra, rb, *, sphere=False, contact=None, exempt=None):
        """Conservative convex separation against candidate triangles, including caps."""
        a, b = np.asarray(a), np.asarray(b)
        r = max(ra, rb)
        lo, hi = np.minimum(a,b)-r, np.maximum(a,b)+r
        ids = self._segment_candidates(lo, hi)
        ids = ids[((self.tri_max[ids]>=lo)&(self.tri_min[ids]<=hi)).all(1)]
        if exempt is not None:
            ids = ids[~np.isin(ids, exempt)]
        if contact is not None and len(ids):
            point, normal = contact
            skin = self._contact_patch(ids, point, normal, r)
            ids = ids[~skin]
        if not len(ids):
            return True
        u = b-a
        length = np.linalg.norm(u)
        if not sphere and length < 1e-8:
            return False
        u = u/max(length,1e-9)
        tri = self.tris[ids]-a
        n = self.tri_normals[ids]
        h = (tri[:,0]*n).sum(1)
        if sphere:
            tri = tri[abs(h)<=r]
            if not len(tri):
                return True
            # Closest point on edges, plus projections inside the face.
            v = np.roll(tri,-1,axis=1)-tri
            t = np.clip(-(tri*v).sum(2)/np.maximum((v*v).sum(2),1e-18),0,1)
            if np.any(((tri+v*t[:,:,None])**2).sum(2)<=r*r):
                return False
            return not np.any((np.cross(v,-tri)*n[abs(h)<=r,None,:]).sum(2).min(1)>=0)
        c = n@u
        radial = np.sqrt(np.maximum(0,1-c*c))
        z = tri@u
        keep = ((z.max(1)>=0)&(z.min(1)<=length)&
                (h>=np.minimum(-ra*radial,c*length-rb*radial))&
                (h<=np.maximum(ra*radial,c*length+rb*radial)))
        if not keep.any():
            return True
        x = np.cross(u,np.eye(3)[np.argmin(abs(u))])
        x /= np.linalg.norm(x)
        angles = np.arange(16)*np.pi/8
        axes = np.outer(x,np.cos(angles))+np.outer(np.cross(u,x),np.sin(angles))
        # Every triangle must lie outside at least one tapered side plane.
        radii = ra+(rb-ra)*z[keep]/length
        return bool(((tri[keep]@axes > radii[:,:,None]).all(1)).any(1).all())

    def backed_relief(self, point, normal):
        """Require bulk inward depth AND neighbouring bulk before suppressing an edge."""
        # Fast bounded check: any exit face within 1.2 mm immediately disqualifies bulk backing.
        near_exit = self.ray_first_hit(point, -normal, t_min=.015, max_dist=1.2)
        if near_exit is not None:
            return False
        # Confirm mesh encloses interior behind the surface (bounded 6 mm inward check avoids full-mesh 25 mm scan).
        if self.ray_first_hit(point, -normal, t_min=1.2, max_dist=6.0) is None:
            # Fallback for very large solid parts (>6 mm thick): verify point is still inside model bbox.
            p_in = point - normal * 1.2
            if not np.all((p_in >= self.bbox_min) & (p_in <= self.bbox_max)):
                return False
        tangent = np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
        tangent /= np.linalg.norm(tangent)
        # Check bulk backing at 0.70 mm and 1.10 mm inward so 0.4-0.6 mm sculpted armor ridges on solid legs
        # are cleanly recognized as solid-backed relief (true <=0.85 mm thin sheets already exited above!).
        for scale in (.70, 1.10):
            origin = point-normal*scale
            rays = [v*sign for v in (tangent,np.cross(normal,tangent)) for sign in (-1,1)]
            if sum(self.ray_first_hit(origin,d,max_dist=0.55) is None for d in rays)<3:
                return False
        return True

    def segment_is_clear(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        *,
        radius: float = 0.35,
        start_trim: float = 0.25,
    ) -> bool:
        """Check whether centerline (plus 4 perimeter rays at ``radius``) avoids the mesh."""
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length <= start_trim + 0.05:
            return True
        d = vec / length
        check_len = length - start_trim
        start = p0 + d * start_trim
        if self.ray_first_hit(start, d, t_min=0.01, max_dist=check_len) is not None:
            return False
        if radius > 0.05:
            ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u = np.cross(d, ref)
            u /= np.linalg.norm(u)
            v = np.cross(d, u)
            for off in (u * radius, -u * radius, v * radius, -v * radius):
                if self.ray_first_hit(start + off, d, t_min=0.01, max_dist=check_len) is not None:
                    return False
        return True

    def _slice_segments(self, z: float, face_ids=None) -> tuple[np.ndarray, np.ndarray]:
        if face_ids is not None:
            active = (self.tri_min[face_ids, 2] <= z) & (self.tri_max[face_ids, 2] >= z)
            return self._intersections(z, face_ids[active])
        right = int(np.searchsorted(self._z_min_sorted, z, side="right"))
        if right == 0:
            return np.empty((0, 2)), np.empty((0, 2))
        left = int(np.searchsorted(self._z_max_prefix[:right], z, side="left"))
        sub = self._z_order[left:right]
        sub = sub[self._z_max_sorted[left:right] >= z]
        return self._intersections(z, sub)

    def _intersections(self, z, sub):
        if len(sub) == 0:
            return np.empty((0, 2)), np.empty((0, 2))

        tris = self.tris[sub]
        zs = tris[:, :, 2] - z
        zs = np.where(np.abs(zs) < 1e-9, 1e-9, zs)
        above = zs > 0.0
        n_above = above.sum(axis=1)
        keep = (n_above == 1) | (n_above == 2)
        if not np.any(keep):
            return np.empty((0, 2)), np.empty((0, 2))
        tris, zs, above, n_above = tris[keep], zs[keep], above[keep], n_above[keep]
        lone_above = n_above == 1
        lone_idx = np.where(lone_above, np.argmax(above, axis=1), np.argmax(~above, axis=1))
        idx_b = (lone_idx + 1) % 3
        idx_c = (lone_idx + 2) % 3
        ar = np.arange(len(tris))
        a, b, c = tris[ar, lone_idx], tris[ar, idx_b], tris[ar, idx_c]
        za, zb, zc = zs[ar, lone_idx], zs[ar, idx_b], zs[ar, idx_c]
        pb = a[:, :2] + (za / (za - zb))[:, None] * (b[:, :2] - a[:, :2])
        pc = a[:, :2] + (za / (za - zc))[:, None] * (c[:, :2] - a[:, :2])
        if getattr(self, "precise_surfaces", False):
            # Preserve crossing orientation across either triangle split.
            pb[~lone_above], pc[~lone_above] = pc[~lone_above], pb[~lone_above]
        return pb, pc

    def rasterize_slice(
        self,
        z: float,
        origin_xy: np.ndarray,
        pixel_mm: float,
        nx: int,
        ny: int,
        *, face_ids=None,
    ) -> np.ndarray:
        """Exact scanline even-odd rasterization of the Z=z cross-section into a (ny, nx) bool mask."""
        p0, p1 = self._slice_segments(z, face_ids)
        mask = np.zeros((ny, nx), dtype=np.bool_)
        if len(p0) == 0:
            return mask

        # Convert segments to pixel Y coordinates (y_center = j + 0.5).
        x0 = (p0[:, 0] - origin_xy[0]) / pixel_mm
        y0 = (p0[:, 1] - origin_xy[1]) / pixel_mm
        x1 = (p1[:, 0] - origin_xy[0]) / pixel_mm
        y1 = (p1[:, 1] - origin_xy[1]) / pixel_mm

        # Ensure y0 <= y1 for clean row spanning.
        swap = y0 > y1
        if np.any(swap):
            x0, x1 = np.where(swap, x1, x0), np.where(swap, x0, x1)
            y0, y1 = np.where(swap, y1, y0), np.where(swap, y0, y1)

        dy = y1 - y0
        valid = dy > 1e-9
        if not np.any(valid):
            return mask
        x0, x1, y0, y1, dy = x0[valid], x1[valid], y0[valid], y1[valid], dy[valid]
        inv_dy = 1.0 / dy

        # Rows j whose center (j + 0.5) lies in [y0, y1).
        j_start = np.maximum(0, np.ceil(y0 - 0.5).astype(np.int32))
        j_end = np.minimum(ny - 1, np.floor(y1 - 0.5).astype(np.int32))
        if getattr(self, "precise_surfaces", False):
            # Strict half-open rows: a shared endpoint contributes once.
            j_start = np.maximum(0, np.ceil(y0-.5-1e-9).astype(np.int32))
            j_end = np.minimum(ny-1, np.ceil(y1-.5-1e-9).astype(np.int32)-1)
        has_rows = j_start <= j_end
        if not np.any(has_rows):
            return mask
        x0, x1, y0, inv_dy = x0[has_rows], x1[has_rows], y0[has_rows], inv_dy[has_rows]
        j_start, j_end = j_start[has_rows], j_end[has_rows]

        counts = j_end - j_start + 1
        seg_ids = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        # Compute exact row index j for each repeated segment crossing.
        cum = np.cumsum(counts)
        offsets = np.arange(len(seg_ids), dtype=np.int32) - np.repeat(cum - counts, counts)
        rows = np.repeat(j_start, counts) + offsets
        y_mid = rows.astype(np.float64) + 0.5
        x_cross = x0[seg_ids] + (y_mid - y0[seg_ids]) * inv_dy[seg_ids] * (x1[seg_ids] - x0[seg_ids])

        # Group by row via lexsort and fill even-odd pairs.
        order = np.lexsort((x_cross, rows))
        rows_s = rows[order]
        xs_s = x_cross[order]
        uniq_r, idx_r, cnt_r = np.unique(rows_s, return_index=True, return_counts=True)
        if getattr(self, "precise_surfaces", False):
            # The parity rule punches holes through overlapping solids. Merge
            # repeated entries only on balanced rows. A reversed inner wall
            # returns winding to zero and thus keeps its cavity.
            signs = np.where(swap[valid][has_rows][seg_ids][order], 1, -1)
            sums = np.add.reduceat(signs, idx_r)
            before = np.cumsum(signs) - signs - np.repeat(np.cumsum(sums)-sums, cnt_r)
            keep = (before == 0) | (before+signs == 0) | np.repeat(sums != 0, cnt_r)
            if not keep.all():
                xs_s = xs_s[keep]
                uniq_r, idx_r, cnt_r = np.unique(rows_s[keep], return_index=True, return_counts=True)
        for r_val, start_i, c in zip(uniq_r.tolist(), idx_r.tolist(), cnt_r.tolist()):
            row_xs = xs_s[start_i : start_i + c]
            n_pairs = len(row_xs) // 2
            for k in range(n_pairs):
                c0 = max(0, int(math.floor(row_xs[2 * k])))
                c1 = min(nx, int(math.ceil(row_xs[2 * k + 1])))
                if c1 > c0:
                    mask[r_val, c0:c1] = True
        return mask

    def analyze_layer_stack(
        self, dz_mm: float = 0.12, pixel_mm: float = 0.12, *, first_z: float | None = None
    ) -> dict[str, Any]:
        """Sweep Z bottom-up, labeling connected components, island births, and merge graph."""
        pad = pixel_mm * 3.0
        origin_xy = self.bbox_min[:2] - pad
        span_xy = (self.bbox_max[:2] + pad) - origin_xy
        nx = int(math.ceil(span_xy[0] / pixel_mm)) + 1
        ny = int(math.ceil(span_xy[1] / pixel_mm)) + 1

        start = self.z_min + dz_mm * 0.5 if first_z is None else first_z
        zs = np.arange(start, self.z_max, dz_mm)
        pixel_area = pixel_mm * pixel_mm
        struct8 = np.ones((3, 3), dtype=np.int32)

        prev_labels = np.zeros((ny, nx), dtype=np.int32)
        components: dict[tuple[int, int], ComponentSliceInfo] = {}
        layer_labels: list[np.ndarray] = []
        solid_3d = np.zeros((len(zs), ny, nx), dtype=np.bool_)
        island_births: list[ComponentSliceInfo] = []

        for layer_idx, z in enumerate(zs.tolist()):
            mask = self.rasterize_slice(z, origin_xy, pixel_mm, nx, ny)
            solid_3d[layer_idx] = mask
            lbl, n_comp = ndimage.label(mask, structure=struct8)
            layer_labels.append(lbl)
            if n_comp > 0:
                slices = ndimage.find_objects(lbl)
                for cid, sl in enumerate(slices, start=1):
                    if sl is None:
                        continue
                    sub_cur = lbl[sl] == cid
                    pix_cnt = int(sub_cur.sum())
                    if pix_cnt == 0:
                        continue
                    area = pix_cnt * pixel_area
                    ys, xs = np.nonzero(sub_cur)
                    y_off, x_off = sl[0].start, sl[1].start
                    cx = float(origin_xy[0] + (xs.mean() + x_off + 0.5) * pixel_mm)
                    cy = float(origin_xy[1] + (ys.mean() + y_off + 0.5) * pixel_mm)
                    bbox = (
                        float(origin_xy[0] + x_off * pixel_mm),
                        float(origin_xy[1] + y_off * pixel_mm),
                        float(origin_xy[0] + sl[1].stop * pixel_mm),
                        float(origin_xy[1] + sl[0].stop * pixel_mm),
                    )
                    # Check exact pixel overlap with previous layer (no dilation -> 0 missed islands).
                    prev_hit = prev_labels[sl][sub_cur]
                    prev_ids = np.unique(prev_hit[prev_hit > 0]).tolist()
                    parents = tuple((layer_idx - 1, int(pid)) for pid in prev_ids)
                    is_birth = len(parents) == 0
                    info = ComponentSliceInfo(
                        layer_idx=layer_idx,
                        label_id=cid,
                        z=z,
                        area_mm2=area,
                        centroid_xy=(cx, cy),
                        bbox_xy=bbox,
                        parent_keys=parents,
                        is_island_birth=is_birth,
                    )
                    components[(layer_idx, cid)] = info
                    if is_birth:
                        island_births.append(info)
            prev_labels = lbl

        # Precompute O(1) true unsupported overhang front: pixels in layer k sticking out
        # past self-supporting 45-deg growth from layer k-1 (1-2 pixel dilation of solid[k-1]).
        self_sup_r = max(1, int(round((dz_mm * 1.15) / pixel_mm)))
        sy, sx = np.ogrid[-self_sup_r : self_sup_r + 1, -self_sup_r : self_sup_r + 1]
        self_disk = (sx * sx + sy * sy) <= self_sup_r * self_sup_r
        overhang_front_3d = np.zeros_like(solid_3d)
        overhang_front_3d[0] = solid_3d[0]
        if len(zs) > 1:
            prev_dil = ndimage.binary_dilation(solid_3d[:-1], structure=self_disk[None, :, :])
            overhang_front_3d[1:] = solid_3d[1:] & (~prev_dil)

        # Precompute O(1) vertical clearance volume dilated by FULL pillar radius + safety margin (~0.85 mm)!
        # Also dilate slightly in Z (+3 layers upward) so knees/knots never clip a sloped belly right above them.
        dil_r = max(2, int(round(0.85 / pixel_mm)))
        yy, xx = np.ogrid[-dil_r : dil_r + 1, -dil_r : dil_r + 1]
        disk = (xx * xx + yy * yy) <= dil_r * dil_r
        precise = getattr(self, "precise_surfaces", False)
        if precise:
            # One 2D distance transform per layer is equivalent to both disk
            # dilations. Skip empty layers (no implicit exterior features).
            dilated_pillar_3d = np.zeros_like(solid_3d)
            dilated_brace_3d = np.zeros_like(solid_3d)
            brace_r = max(2, int(round(1.35 / pixel_mm)))
            for i, mask in enumerate(solid_3d):
                if mask.any():
                    dist = ndimage.distance_transform_edt(~mask)
                    dilated_pillar_3d[i] = dist <= dil_r
                    dilated_brace_3d[i] = dist <= brace_r
        else:
            dilated_pillar_3d = ndimage.binary_dilation(solid_3d, structure=disk[None, :, :])
        # blocked_below[k, y, x] == True iff any layer <= k has model within full pillar+margin radius.
        blocked_below = np.logical_or.accumulate(dilated_pillar_3d, axis=0)

        # Generous clearance volume (~1.4 mm in XY + Z) for truss cross-braces so they NEVER
        # resin-bridge or fuse onto nearby hanging limbs/capes/weapons!
        brace_r = max(2, int(round(1.35 / pixel_mm)))
        by, bx = np.ogrid[-brace_r : brace_r + 1, -brace_r : brace_r + 1]
        brace_disk = (bx * bx + by * by) <= brace_r * brace_r
        if not precise:
            dilated_brace_3d = ndimage.binary_dilation(solid_3d, structure=brace_disk[None, :, :])
        # Also dilate slightly in Z (+/- 3 layers) so braces stay well below any horizontal overhang.
        z_pad = max(1, int(round(0.60 / dz_mm)))
        dilated_brace_3d = ndimage.binary_dilation(
            dilated_brace_3d, structure=np.ones((2 * z_pad + 1, 1, 1), dtype=np.bool_)
        )

        return {
            "zs": zs,
            **({"origin_z": start - .5 * dz_mm} if first_z is not None else {}),
            "origin_xy": origin_xy,
            "pixel_mm": pixel_mm,
            "nx": nx,
            "ny": ny,
            "dz_mm": dz_mm,
            "solid_3d": solid_3d,
            "dilated_pillar_3d": dilated_pillar_3d,
            "dilated_brace_3d": dilated_brace_3d,
            "overhang_front_3d": overhang_front_3d,
            "blocked_below": blocked_below,
            "components": components,
            "layer_labels": layer_labels,
            "island_births": island_births,
        }

    def birth_pixel_contact(self, stack, key):
        """Find the lower wall of a real span even when no pixel centre hits it."""
        li, label = key
        z = stack["zs"][li]
        px, origin = stack["pixel_mm"], stack["origin_xy"]
        labels = stack["layer_labels"][li]
        left, right = self._slice_segments(z)
        rows = np.flatnonzero((labels == label).any(1))
        if not len(rows):
            return None
        for row in sorted(rows, key=lambda i: abs(i-rows.mean()))[:12]:
            y = origin[1] + (row+.5)*px
            spans = (left[:,1] > y) != (right[:,1] > y)
            a, b = left[spans], right[spans]
            xs = np.sort(a[:,0] + (b[:,0]-a[:,0])*(y-a[:,1])/(b[:,1]-a[:,1]))
            if not len(xs):
                continue
            # Evaluate between consecutive intersections, including thin
            # spans clipped by a pixel boundary. A downward hit must enter
            # the same birth label, in this actual layer.
            for col in np.flatnonzero(labels[row] == label):
                x = origin[0] + col*px
                cuts = np.r_[x, xs[(xs>x)&(xs<x+px)], x+px]
                for lo, hi in zip(cuts[:-1],cuts[1:]):
                    if hi-lo < 1e-7 or np.searchsorted(xs,(lo+hi)/2)%2 == 0:
                        continue
                    seed = np.array([(lo+hi)/2,y,z])
                    hit = self.ray_hit_face(seed, [0.,0.,-1.], t_min=0.,max_dist=stack["dz_mm"])
                    if hit and self.tri_normals[hit[1],2] < -.01:
                        seed[2] -= hit[0]
                        return seed, self.tri_normals[hit[1]]
        return None

    def lowest_surface_point_in_box(
        self,
        bbox_xy: tuple[float, float, float, float],
        z_lo: float,
        z_hi: float,
        fallback_xy: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find exact lowest downward-facing surface point & normal inside an island's footprint."""
        x0, y0, x1, y1 = bbox_xy
        pad = 0.20
        cands = self._segment_candidates(
            np.array([x0 - pad, y0 - pad, z_lo]),
            np.array([x1 + pad, y1 + pad, z_hi]),
        )
        if len(cands) > 0:
            # Prefer triangles with downward normal inside box.
            nrm = self.tri_normals[cands]
            cen = self.tri_centroids[cands]
            in_xy = (
                (cen[:, 0] >= x0 - pad) & (cen[:, 0] <= x1 + pad)
                & (cen[:, 1] >= y0 - pad) & (cen[:, 1] <= y1 + pad)
            )
            sub = cands[in_xy]
            if len(sub) > 0:
                down = sub[self.tri_normals[sub, 2] < -0.15]
                pick_pool = down if len(down) > 0 else sub
                # Pick triangle with lowest min-Z vertex!
                best_i = int(pick_pool[np.argmin(self.tri_min[pick_pool, 2])])
                tri = self.tris[best_i]
                v_idx = int(np.argmin(tri[:, 2]))
                # Blend slightly toward centroid so tip isn't perched off a razor vertex
                pt = 0.7 * tri[v_idx] + 0.3 * self.tri_centroids[best_i]
                nm = self.tri_normals[best_i]
                if nm[2] > -0.1:
                    nm = np.array([0.0, 0.0, -1.0])
                return pt, nm
        return np.array([fallback_xy[0], fallback_xy[1], z_lo]), np.array([0.0, 0.0, -1.0])

    def is_texture_bump(self, point, layer: float, pixel: float = 0.025) -> bool:
        """Track a small first-layer patch into a wall, with no skipped layers."""
        n = int(round(1.2 / pixel))
        origin = np.asarray(point[:2]) - n * pixel / 2
        prev = None
        for step in (1, 2, 3):
            # Sample just below a boundary to avoid coincident face parity artifacts.
            mask = self.rasterize_slice(point[2] + step * layer - 1e-6, origin, pixel, n, n)
            labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
            if prev is None:
                cid = labels[n // 2, n // 2]
                if not cid:
                    return False
                prev = labels == cid
                if prev.sum() * pixel**2 >= 0.06:
                    return False
                continue
            ids = np.unique(labels[prev])
            ids = ids[ids > 0]
            if len(ids) != 1:
                return False
            prev = labels == ids[0]
            if prev.sum() * pixel**2 >= 0.25 and (
                prev[[0, -1], :].any() or prev[:, [0, -1]].any()
            ):
                return True
        return False

    def find_fine_mesh_minima(
        self,
        print_layer_mm: float = 0.03,
        *,
        micro_pixel_mm: float = 0.025,
        min_island_area_mm2: float = 0.018,
        cluster_xy_mm: float = 0.22,
        filter_texture: bool = True,
    ) -> list[dict[str, Any]]:
        """Exact continuous-geometry Morse local-minima detector verified at ``print_layer_mm``.

        Catches fine miniature details (teeth, fingers, claws, blade tips, hair strands)
        that fall between coarser global Z slices or below coarser XY pixels, while using a
        local ``print_layer_mm`` high-res micro-slice to reject sub-layer mesh jitter.
        """
        # 1. Fast vectorized vertex welding (1e-4 mm tolerance) -> unique vertices & face indices.
        verts_flat = self.tris.reshape(-1, 3)
        q = np.round(verts_flat * 1e4).astype(np.int64)
        # Lexsort on (z, y, x) so duplicates are adjacent and lowest Z comes first.
        order = np.lexsort((q[:, 0], q[:, 1], q[:, 2]))
        q_s = q[order]
        changed = np.empty(len(q_s), dtype=np.bool_)
        changed[0] = True
        changed[1:] = np.any(q_s[1:] != q_s[:-1], axis=1)
        uniq_idx = np.nonzero(changed)[0]
        inv_sorted = np.cumsum(changed) - 1
        inv = np.empty(len(q_s), dtype=np.int32)
        inv[order] = inv_sorted

        uniq_v = verts_flat[order[uniq_idx]]
        faces = inv.reshape(-1, 3)
        n_v = len(uniq_v)
        vz = uniq_v[:, 2]

        # 2. Vectorized 1-ring strict local-minimum test across all mesh edges.
        e_u = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
        e_v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        eps = 1e-5
        has_lower = np.zeros(n_v, dtype=np.bool_)
        u_higher = vz[e_v] < (vz[e_u] - eps)
        v_higher = vz[e_u] < (vz[e_v] - eps)
        np.logical_or.at(has_lower, e_u[u_higher], True)
        np.logical_or.at(has_lower, e_v[v_higher], True)

        # Propagate across flat equal-Z plateaus so non-minimum flat ledges are eliminated.
        eq_mask = np.abs(vz[e_u] - vz[e_v]) <= eps
        if np.any(eq_mask):
            eq_u, eq_v = e_u[eq_mask], e_v[eq_mask]
            for _ in range(6):
                prop_u = has_lower[eq_v] & (~has_lower[eq_u])
                prop_v = has_lower[eq_u] & (~has_lower[eq_v])
                if not (np.any(prop_u) or np.any(prop_v)):
                    break
                np.logical_or.at(has_lower, eq_u[prop_u], True)
                np.logical_or.at(has_lower, eq_v[prop_v], True)

        min_vids = np.nonzero(~has_lower)[0]
        if len(min_vids) == 0:
            return []

        # Compute approximate vertex downward normals from incident faces for candidate minima.
        min_pts = uniq_v[min_vids]
        # Sort ascending by Z and cluster spatially close minima (e.g. flat bottom face vertices).
        z_ord = np.argsort(min_pts[:, 2])
        min_pts = min_pts[z_ord]
        clustered: list[np.ndarray] = []
        for p in min_pts:
            if clustered:
                arr = np.asarray(clustered)
                dxy2 = (arr[:, 0] - p[0]) ** 2 + (arr[:, 1] - p[1]) ** 2
                dz = np.abs(arr[:, 2] - p[2])
                if np.any((dxy2 <= cluster_xy_mm * cluster_xy_mm) & (dz <= max(0.08, print_layer_mm * 2.5))):
                    continue
            clustered.append(p)

        # 3. Verify each local minimum at true ``print_layer_mm`` Z / ``micro_pixel_mm`` XY precision!
        half_win = 0.60
        n_pix = int(round((2.0 * half_win) / micro_pixel_mm))
        struct8 = np.ones((3, 3), dtype=np.int32)
        px_area = micro_pixel_mm * micro_pixel_mm
        confirmed: list[dict[str, Any]] = []

        for p in clustered:
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            origin_xy = np.array([px - half_win, py - half_win], dtype=np.float64)
            z_check = pz + print_layer_mm
            z_below = pz - 0.005
            mask_above = self.rasterize_slice(z_check, origin_xy, micro_pixel_mm, n_pix, n_pix)
            if not mask_above.any():
                continue
            lbl, n_c = ndimage.label(mask_above, structure=struct8)
            if n_c == 0:
                continue
            # Pick the connected component at z_check containing/closest to patch center.
            ci = n_pix // 2
            cid = int(lbl[ci, ci])
            if cid == 0:
                # Search tiny 5x5 neighborhood around center in case of steep needle shift over 0.03 mm.
                patch = lbl[max(0, ci - 3) : min(n_pix, ci + 4), max(0, ci - 3) : min(n_pix, ci + 4)]
                nz = patch[patch > 0]
                if len(nz) == 0:
                    continue
                cid = int(nz[0])

            comp_mask = lbl == cid
            area = float(comp_mask.sum()) * px_area
            if area < min_island_area_mm2:
                continue

            mask_below = self.rasterize_slice(z_below, origin_xy, micro_pixel_mm, n_pix, n_pix)
            if np.any(comp_mask & mask_below):
                # Connected to already-printed geometry below -> NOT a disconnected island!
                continue

            if filter_texture and area < 0.06 and self.is_texture_bump(p, print_layer_mm, micro_pixel_mm):
                continue

            # Confirmed genuine print-layer-precision island! Find exact downward normal nearby.
            surf_pt, surf_n = self.lowest_surface_point_in_box(
                (px - 0.08, py - 0.08, px + 0.08, py + 0.08),
                pz - 0.03,
                pz + print_layer_mm + 0.03,
                (px, py),
            )
            if getattr(self, "precise_surfaces", False):
                # The broad-box helper can return a side or the centre of a
                # long triangle many layers away from the local minimum.
                ids = np.unique(self._segment_candidates(p-1e-5,p+1e-5))
                ids = ids[(self.tri_normals[ids,2]<-.01) &
                          (np.linalg.norm(self.tris[ids]-p,axis=2).min(1)<1e-5)]
                if len(ids):
                    f = ids[self.tri_normals[ids,2].argmin()]
                    d = self.tri_centroids[f]-p
                    surf_pt = p+d*min(.3, .02/max(np.linalg.norm(d),1e-12),
                                      .4*print_layer_mm/max(d[2],1e-12))
                    surf_n = self.tri_normals[f]
            confirmed.append({
                "point": surf_pt,
                "normal": surf_n,
                "z": float(surf_pt[2]),
                "micro_area_mm2": round(area, 5),
                "source": "mesh_minima",
            })
        return confirmed
