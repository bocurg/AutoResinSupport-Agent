"""Per-face surface policy. Raw and posed meshes must have matching face order."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .mesh_ops import TriangleSoupEngine


@dataclass
class SurfaceMap:
    labels: np.ndarray
    confidence: np.ndarray
    boundaries: dict
    terminal_core: np.ndarray | None = None
    sole_group: np.ndarray | None = None
    protection_reason: np.ndarray | None = None
    shell_id: np.ndarray | None = None
    local_patch_id: np.ndarray | None = None
    closed_faces: np.ndarray | None = None

    user_sacrificial: np.ndarray | None = None
    user_protected: np.ndarray | None = None
    sacrificial_rim: tuple | None = None
    protected_rim: tuple | None = None

    def sacrificial_inset(self, face, point):
        if self.user_sacrificial is None or not self.user_sacrificial[face]:
            return 0.
        return np.inf if self.sacrificial_rim is None else self._distance(self.sacrificial_rim, point)

    def protected_distance(self, point):
        if self.user_protected is None or not np.any(self.user_protected):
            return np.inf
        return 0. if self.protected_rim is None else self._distance(self.protected_rim, point)

    def inset(self, face, point):
        return self._distance(self.boundaries.get(face), point)

    @staticmethod
    def _distance(edges, point):
        if edges is None:
            return 0.
        if isinstance(edges, tuple):
            lines, tree, max_half = edges
            # Any closer segment has a midpoint within best + its half length.
            upper, _ = tree.query(point)
            edges = lines[tree.query_ball_point(point, upper + max_half + 1e-8)]
        if not len(edges):
            return 0.
        v = edges[:, 1] - edges[:, 0]
        d = point - edges[:, 0]
        t = np.clip((d*v).sum(1) / np.maximum((v*v).sum(1), 1e-12), 0, 1)
        return np.linalg.norm(d-v*t[:, None], axis=1).min()


def _terminal(engine, center, normal, area):
    # Compare two orthogonal chords at inward section depths (supports both solid cuts & recessed annular sockets).
    u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    u /= np.linalg.norm(u)
    chords = []
    cap_hits = 0
    for depth in (.3, .8, 1.5):
        p = center - normal*depth
        cap = engine.ray_first_hit(p, normal, t_min=.001, max_dist=depth+.06)
        if cap is not None and abs(cap-depth) <= .055:
            cap_hits += 1
        row = []
        for axis in (u, np.cross(normal, u)):
            for sign in (-1, 1):
                hit = engine.ray_first_hit(p, axis*sign, t_min=.001, max_dist=10.0)
                if hit is None:
                    return False
                row.append(hit)
        chords.append(row)
    c = np.asarray(chords)
    widths = c[:, ::2]+c[:, 1::2]
    # Case 1: Solid terminal cut (cap present at all 3 depths, solid limb continues inward).
    if cap_hits == 3:
        axial = engine.ray_first_hit(center,-normal,t_min=.01,max_dist=1.1*widths.max())
        return (axial is None and np.all(c > .15) and np.all(np.ptp(c, axis=0) < .45*c.mean(0))
                and np.all(abs(widths.prod(1)/area-1) < .65)
                and widths.max() < 3*widths.min() and widths.max() <= 9)
    # Case 2: Recessed annular mating socket (hollow center hitting parallel socket floor 0.4..3.5 mm deep).
    if cap_hits == 0:
        hit_floor = engine.ray_hit_face(center, -normal, t_min=.35, max_dist=3.5)
        if hit_floor is not None:
            floor_d, floor_face = hit_floor
            if float(engine.tri_normals[floor_face] @ normal) >= 0.85:
                w0 = widths[:2]
                return bool(
                    np.all(c[:2] > .35)
                    and w0.max() <= 8.5
                    and w0.max() < 2.2 * w0.min()
                    and 2.0 <= area <= w0.max() ** 2
                )
    return False


def shell_occupancy(e, points, shells, closed):
    """Signed crossings per closed shell. Opposite nested walls enclose a void.

    Project along a non-grid direction so shared horizontal slice edges do not
    systematically double count. Chunk by candidate count, not model size.
    """
    n = len(points)
    winding = np.zeros(n, int)
    contained = np.zeros(n, bool)
    if not n or not closed.any():
        return winding, contained
    axis = np.array([.271831, .141423, 1.])
    uv = points[:, :2] - points[:, 2:] * axis[:2]
    tree = cKDTree(uv)
    flat = e.tris[:, :, :2] - e.tris[:, :, 2:] * axis[:2]
    center = flat.mean(1)
    radius = np.linalg.norm(flat-center[:, None], axis=2).max(1)
    a, b = flat[:, 1]-flat[:, 0], flat[:, 2]-flat[:, 0]
    det = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    ids = np.flatnonzero(closed & (abs(det) > 1e-13))
    pairs, signs = [], []
    counts = tree.query_ball_point(center[ids], radius[ids], return_length=True)
    cuts = np.unique(np.cumsum(counts)//250000, return_index=True)[1]
    for chunk in np.split(np.arange(len(ids)), cuts[1:]):
        if not counts[chunk].sum():
            continue
        faces = ids[chunk]
        hit = tree.query_ball_point(center[faces], radius[faces])
        i = np.repeat(faces, counts[chunk])
        q = np.concatenate(hit).astype(int)
        x, y = (uv[q] - flat[i, 0]).T
        u = (x*b[i, 1] - y*b[i, 0])/det[i]
        v = (y*a[i, 0] - x*a[i, 1])/det[i]
        dz = e.v0[i, 2] + u*e.e1[i, 2] + v*e.e2[i, 2] - points[q, 2]
        good = (u >= 0) & (v >= 0) & (u+v <= 1) & (dz > 1e-8)
        pairs.append(shells[i[good]].astype(np.int64)*n + q[good])
        signs.append(np.sign(det[i[good]]))
    if pairs:
        keys, inv = np.unique(np.concatenate(pairs), return_inverse=True)
        signed = np.sign(np.bincount(inv.ravel(), weights=np.concatenate(signs))).astype(int)
        np.add.at(winding, keys % n, signed)
        contained[keys[signed != 0] % n] = True
    return winding, contained


def _precise_groups(e, stack, candidates, cells, result):
    pts, ns = e.tri_centroids[candidates], e.tri_normals[candidates]
    signature = np.zeros(len(pts), int)
    if stack is not None:
        px, dz = stack["pixel_mm"], stack["dz_mm"]
        solid = stack["solid_3d"]
        for scale in (1., 2., 3.125):
            q = pts + ns*(max(px, dz)*scale)
            ijk = np.floor((q-[*stack["origin_xy"], stack.get("origin_z", e.z_min)])/[px, px, dz]).astype(int)
            ok = ((ijk >= 0) & (ijk < solid.shape[::-1])).all(1)
            signature *= 2
            signature[ok] += solid[tuple(ijk[ok].T[::-1])]
    shells = result.shell_id[candidates]
    keys = np.c_[cells, shells, result.local_patch_id[candidates], signature]
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    # Include neighbouring cells. Every face in a mixed neighbourhood gets
    # its own directions, independent of input order and normal quantisation.
    vox, rev = np.unique(cells[:, :3], axis=0, return_inverse=True)
    rev = rev.ravel()
    lo, hi = np.full(len(vox), np.inf), np.full(len(vox), -np.inf)
    code = shells.astype(np.int64)*8 + signature
    np.minimum.at(lo, rev, code)
    np.maximum.at(hi, rev, code)
    i, j = cKDTree(vox).query_pairs(1., p=np.inf, output_type="ndarray").T
    mixed = lo != hi
    diff = (lo[i] != hi[j]) | (hi[i] != lo[j])
    mixed[i[diff]] = mixed[j[diff]] = True
    order = np.lexsort((*ns.T, *pts.T, group))
    independent = mixed[rev] | (stack is None)
    group[independent] = len(group) + np.flatnonzero(independent)
    _, idx, inv = np.unique(group[order], return_index=True, return_inverse=True)
    reverse = np.empty(len(order), int)
    reverse[order] = inv.ravel()
    return order[idx], reverse


def contact_reason(e, surfaces, pt, n):
    """Local signed crossing check at the contact, including partially buried faces."""
    origin = np.asarray(pt) + n*.0005
    d = np.array([.0314159, .0271828, 1.])
    ids = np.unique(e._segment_candidates(origin, origin+d*(e.z_max-origin[2]+.01)))
    ids = ids[surfaces.closed_faces[ids]]
    if len(ids):
        p = np.cross(d, e.e2[ids])
        det = (p*e.e1[ids]).sum(1)
        valid = abs(det) > 1e-12
        ids, p, det = ids[valid], p[valid], det[valid]
        off = origin-e.v0[ids]
        q = np.cross(off, e.e1[ids])
        u, v = (off*p).sum(1)/det, (q@d)/det
        t = (q*e.e2[ids]).sum(1)/det
        sel = (u >= 0) & (v >= 0) & (u+v <= 1) & (t > 1e-8)
        sign = np.sign(np.bincount(surfaces.shell_id[ids[sel]], weights=np.sign(det[sel])))
        if sign.sum():
            return "INTERNAL"
        if sign.any():
            return "ENCLOSED"
    return ""


def contact_visibility(e, pt, n):
    """Recompute the same 12-direction policy at the exact contact point."""
    hits = near = 0
    for j in range(12):
        z = (j+.5)/12
        r = np.sqrt(1-z*z)
        d = np.array([r*np.cos(j*2.4), r*np.sin(j*2.4), z])
        hit = e.ray_first_hit(pt, d if n@d >= 0 else -d, t_min=.0001, max_dist=6.)
        hits += hit is not None
        near += hit is not None and hit < 1.5
    if hits == 12 and near >= 10:
        return "PROTECTED"
    return "HIDDEN" if hits >= 9 else "VISIBLE"


def classify_surfaces(triangles, raw_triangles=None, *, engine=None, stack=None, adjacency=False,
                      precise=False, protected_regions=(), face_mask=None):
    e = engine or TriangleSoupEngine(triangles)
    raw = e.tris if raw_triangles is None else np.asarray(raw_triangles, float)
    if raw.shape != e.tris.shape:
        raise ValueError("Raw and posed face arrays must correspond")
    n = len(raw)
    labels = np.full(n, "VISIBLE", dtype="U10")
    score = np.full(n, .5)
    result = SurfaceMap(labels, score, {})
    normals = e.tri_normals
    # Weld STL vertices and pair undirected edges, excluding non-manifold seams.
    _, ids = np.unique(np.round(raw.reshape(-1, 3), 5), axis=0, return_inverse=True)
    v = ids.reshape(-1, 3)
    edges = np.sort(np.stack((v, np.roll(v, -1, 1)), axis=2).reshape(-1, 2))
    keys = edges[:, 0].astype(np.int64)*(3*n)+edges[:, 1]
    order = keys.argsort(kind="stable")
    _, first, counts = np.unique(keys[order], return_index=True, return_counts=True)
    ix = first[counts == 2]
    a, b = order[ix], order[ix+1]
    dots = (normals[a//3]*normals[b//3]).sum(1)
    # Tight 4.5-deg crease threshold breaks sculpted micro-bevels cleanly while keeping true flat cuts intact.
    flat = dots >= np.cos(np.deg2rad(4.5))
    graph = coo_matrix((np.ones(flat.sum()), (a[flat]//3, b[flat]//3)), shape=(n,n))
    _, group = connected_components(graph, directed=False)
    if precise:
        welded = coo_matrix((np.ones(len(a)), (a//3, b//3)), shape=(n, n))
        _, shell = connected_components(welded, directed=False)
        paired = np.zeros(3*n, bool)
        paired[a] = paired[b] = True
        closed = ~np.isin(shell, np.unique(shell[~paired.reshape(-1, 3).all(1)]))
        result.shell_id, result.local_patch_id, result.closed_faces = shell, group, closed
        result.protection_reason = np.full(n, "", dtype="U10")
    sharp = np.zeros(3*n, bool)
    sharp[a] = sharp[b] = dots <= np.cos(np.deg2rad(20))
    inner = np.zeros(3*n, bool)
    inner[a[flat]] = inner[b[flat]] = True
    rn = np.cross(raw[:,1]-raw[:,0], raw[:,2]-raw[:,0])
    rn /= np.maximum(np.linalg.norm(rn,axis=1,keepdims=True), 1e-12)
    bottom = raw[:,:,2].min()
    # 1. Detect bottom SOLE zones in raw coordinates (tolerant of sculpted boot bevels/treads).
    sole_cand = (raw.mean(axis=1)[:, 2] <= bottom + 0.65) & (rn[:, 2] <= -0.82)
    if sole_cand.any():
        sf = np.flatnonzero(sole_cand)
        s_edges_mask = sole_cand[a // 3] & sole_cand[b // 3]
        if s_edges_mask.any():
            s_graph = coo_matrix(
                (np.ones(s_edges_mask.sum()), (a[s_edges_mask] // 3, b[s_edges_mask] // 3)),
                shape=(n, n),
            )
            _, s_grp = connected_components(s_graph, directed=False)
            s_areas = np.bincount(s_grp, e.tri_areas)
            result.sole_group = s_grp
            keep_sole = sole_cand & (s_areas[s_grp] >= 2.0)
        else:
            keep_sole = sole_cand if e.tri_areas[sf].sum() >= 2.0 else np.zeros(n, bool)
        if keep_sole.any():
            labels[keep_sole] = "SOLE"
            score[keep_sole] = 0.96 if raw_triangles is not None else 0.75

    # 2. Detect planar terminal MATING sockets (wrist cuts, neck sockets, backpack ports).
    areas = np.bincount(group, e.tri_areas)
    ids = np.flatnonzero((areas[group] >= 2.0) & (labels != "SOLE"))
    ids = ids[group[ids].argsort(kind="stable")]
    for f in np.split(ids, np.flatnonzero(np.diff(group[ids]))+1):
        if not len(f):
            continue
        weights = e.tri_areas[f]
        normal = np.average(normals[f], axis=0, weights=weights)
        normal /= max(np.linalg.norm(normal), 1e-10)
        center = np.average(e.tri_centroids[f], axis=0, weights=weights)
        # Keep the tight planar core (drops 1-ring micro-bevel stragglers on sculpted meshes).
        core_m = (normals[f] @ normal >= np.cos(np.deg2rad(8))) & (
            np.abs((e.tri_centroids[f] - center) @ normal) <= 0.08
        )
        f_core = f[core_m]
        if len(f_core) == 0:
            continue
        w_core = e.tri_areas[f_core]
        if w_core.sum() < 2.0:
            continue
        normal = np.average(normals[f_core], axis=0, weights=w_core)
        normal /= max(np.linalg.norm(normal), 1e-10)
        center = np.average(e.tri_centroids[f_core], axis=0, weights=w_core)
        if abs((e.tri_centroids[f_core] - center) @ normal).max() > 0.08:
            continue
        rim = (3*f_core[:,None]+np.arange(3)).ravel()
        rim = rim[~inner[rim]]
        if not len(rim):
            continue
        # On CAD boxes all rim edges are sharp (>=38 deg); on ZBrush sculpts micro-bevels bend gradually,
        # so require either >=40% crease edges OR terminal cross-section verification.
        is_cad_sharp = bool(sharp[rim].mean() >= 0.40)
        if not is_cad_sharp and w_core.sum() > 25.0:
            continue
        if _terminal(e, center, normal, float(w_core.sum())):
            labels[f_core], score[f_core] = "MATING", 0.88 if is_cad_sharp else 0.80

    if adjacency:
        # Propagate from core triangles across welded edges only. A face
        # close in space on a different shell cannot inherit the terminal.
        from scipy.sparse.csgraph import dijkstra
        core = np.flatnonzero(labels == "MATING")
        result.terminal_core = np.full(n, -1, int)
        if len(core):
            left, right = a//3, b//3
            cost = np.linalg.norm(e.tri_centroids[left]-e.tri_centroids[right], axis=1)
            graph = coo_matrix((cost, (left, right)), shape=(n,n)).tocsr()
            dist, _, sources = dijkstra(graph, directed=False, indices=core,
                                         min_only=True, return_predecessors=True, limit=.35)
            ok = np.isfinite(dist)
            result.terminal_core[ok] = sources[ok]

    # Fixed hemisphere. Share samples within a small oriented surface voxel.
    candidates = np.flatnonzero(labels == "VISIBLE")
    cells = np.c_[np.floor(e.tri_centroids[candidates]/.65), np.round(normals[candidates]*2)]
    if precise:
        reps, inverse = _precise_groups(e, stack, candidates, cells, result)
    else:
        _, reps, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    reps = candidates[reps]
    hits, near = _hemisphere(e, reps, stack)
    hits, near = hits[inverse.ravel()], near[inverse.ravel()]
    if precise:
        retry = (hits == 12) & (near >= 10) & (candidates != reps[inverse])
        if retry.any():
            hits[retry], near[retry] = _hemisphere(e, candidates[retry], stack)
    labels[candidates[hits >= 9]] = "HIDDEN"
    labels[candidates[(hits == 12)&(near >= 10)]] = "PROTECTED"
    score[candidates] = np.maximum(hits,12-hits)/12
    if precise:
        reason = result.protection_reason
        reason[labels == "PROTECTED"] = "OCCLUDED"
        winding, contained = shell_occupancy(e, e.tri_centroids + normals*.0005, shell, closed)
        reason[contained] = "ENCLOSED"
        reason[winding != 0] = "INTERNAL"
        reason[e.tri_areas <= 1e-12] = "UNCERTAIN"
        for box in protected_regions:
            inside = ((e.tri_centroids >= box[:3]) & (e.tri_centroids <= box[3:])).all(1)
            reason[inside] = "USER_ROI"
        labels[reason != ""] = "PROTECTED"
        score[contained | (reason == "USER_ROI")] = 1.
        score[reason == "UNCERTAIN"] = 0.
    if face_mask is not None:
        if face_mask.face_count != n:
            raise ValueError("mask does not match raw triangle count")
        result.user_sacrificial = face_mask.user_sacrificial
        result.user_protected = face_mask.user_protected
        allowed = result.user_sacrificial & (labels != "PROTECTED")
        rim = np.repeat(allowed, 3)
        shared = allowed[a//3] & allowed[b//3]
        rim[a[shared]] = rim[b[shared]] = False
        ix = np.flatnonzero(rim)[:, None]
        if len(ix):
            lines = e.tris[ix//3, (ix+[0, 1])%3]
            half = .5*np.linalg.norm(lines[:, 1]-lines[:, 0], axis=1).max()
            result.sacrificial_rim = lines, cKDTree(lines.mean(1)), half
        if np.any(result.user_protected):
            p_rim = np.repeat(result.user_protected, 3)
            p_shared = result.user_protected[a//3] & result.user_protected[b//3]
            p_rim[a[p_shared]] = p_rim[b[p_shared]] = False
            pix = np.flatnonzero(p_rim)[:, None]
            if len(pix):
                plines = e.tris[pix//3, (pix+[0, 1])%3]
                phalf = .5*np.linalg.norm(plines[:, 1]-plines[:, 0], axis=1).max()
                result.protected_rim = plines, cKDTree(plines.mean(1)), phalf
    return _boundaries(result, e, a, b)


def _march_volume(points,dirs,origin,spacing,solid,t):
    """Same ordered sample positions as _hemisphere, with bounded scratch space.

    Index the three axes separately. Only points with no hit in the current
    block advance, and out-of-volume indices never read a wrapped voxel.
    """
    result = np.full(len(points),99.,float)
    todo = np.arange(len(points))
    grid = solid.ravel()
    nz,ny,nx = solid.shape
    for first in range(0,len(t),16):
        if not len(todo):
            break
        step = t[None,first:first+16]
        def index(axis):
            xyz = points[todo,axis,None] + dirs[todo,axis,None]*step
            return np.floor((xyz-origin[axis])/spacing[axis]).astype(np.int32)
        x,y,z = index(0),index(1),index(2)
        valid = (x>=0)&(x<nx)&(y>=0)&(y<ny)&(z>=0)&(z<nz)
        linear = (z*ny+y)*nx+x
        linear[~valid] = 0
        mask = valid & grid[linear]
        hit = mask.any(axis=1)
        result[todo[hit]] = t[first+mask[hit].argmax(1)]
        todo = todo[~hit]
    return result


def _hemisphere(e, reps, stack):
    normals = e.tri_normals
    hits = np.zeros(len(reps), int)
    near = hits.copy()
    for start in range(0,len(reps),2048):
        sl = slice(start,start+2048)
        points, ns = e.tri_centroids[reps[sl]], normals[reps[sl]]
        for j in range(12):
            z = (j+.5)/12
            r = np.sqrt(1-z*z)
            d = np.array([r*np.cos(j*2.4), r*np.sin(j*2.4), z])
            dirs = np.where((ns@d >= 0)[:,None], d, -d)
            if stack is None:
                dist = np.array([e.ray_first_hit(p,u,max_dist=6) or 99 for p,u in zip(points,dirs)])
            else:
                # March in the existing posed volume, ignoring the origin voxel.
                dz, px = stack["dz_mm"], stack["pixel_mm"]
                step = max(px,dz)
                t = np.arange(2*step,6.01,step)
                if not len(t):
                    continue
                if getattr(e,"block_visibility",False):
                    dist = _march_volume(points,dirs,(*stack["origin_xy"],stack.get("origin_z", e.z_min)),
                                         (px,px,dz),stack["solid_3d"],t)
                    hits[sl] += dist <= 6
                    near[sl] += dist < 1.5
                    continue
                xyz = points[:,None,:]+dirs[:,None,:]*t[None,:,None]
                idx = np.floor((xyz-[*stack["origin_xy"],stack.get("origin_z", e.z_min)])/[px,px,dz]).astype(int)
                solid = stack["solid_3d"]
                valid = ((idx >= 0)&(idx < solid.shape[::-1])).all(2)
                mask = np.zeros_like(valid)
                mask[valid] = solid[tuple(idx[valid].T[::-1])]
                dist = np.where(mask.any(1), t[mask.argmax(1)], 99)
            hits[sl] += dist <= 6
            near[sl] += dist < 1.5
    return hits, near


def _boundaries(result, e, a, b):
    labels = result.labels
    n = len(labels)
    # Recompute after all overrides. Include holes, open seams and clipped planar cores.
    interior = np.zeros(3*n, bool)
    same = labels[a//3] == labels[b//3]
    interior[a[same]] = interior[b[same]] = True
    for label in ("SOLE", "MATING", "HIDDEN"):
        faces = np.flatnonzero(labels == label)
        rim = (3*faces[:, None] + np.arange(3)).ravel()
        rim = rim[~interior[rim]]
        if len(rim):
            lines = e.tris[rim[:,None]//3, (rim[:,None]+[0,1])%3]
            half = .5 * np.linalg.norm(lines[:,1]-lines[:,0], axis=1).max()
            boundary = (lines, cKDTree(lines.mean(1)), half)
            result.boundaries.update(dict.fromkeys(faces, boundary))
    return result
