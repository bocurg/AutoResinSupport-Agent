"""Branch-local support witnesses and trailing supply windows for v0.7.4."""
from collections import Counter,defaultdict
import math
import numpy as np
from scipy.spatial import cKDTree

from .birth_footprint import _adjacency, _tangent_walk


def lineages(comps):
    """Keep the unique dominant trunk at a tiny side merge or split.

    A continuation must win in both directions. A sibling never inherits it.
    """
    children = defaultdict(list)
    for k,info in comps.items():
        for parent in info.parent_keys:
            children[parent].append(k)

    def trunk(keys):
        if not keys:
            return None
        if len(keys)==1:
            return keys[0]
        best = max(keys,key=lambda k:comps[k].area_mm2)
        if comps[best].area_mm2 >= .85*sum(comps[k].area_mm2 for k in keys):
            return best
        return None

    result = {}
    for k in sorted(comps):
        parent = trunk(comps[k].parent_keys)
        result[k] = result[parent] if parent and trunk(children[parent])==k else k
    return result


def same_front(p,n,branch,q,m,other):
    if branch is None or branch != other or n@m < .62:
        return False
    # On a rounded lip the two offsets have opposite signs. A parallel
    # displaced ledge retains the full step height in the mean-normal test.
    chord = q-p
    length = float(np.linalg.norm(chord))
    angle_term = math.sqrt(max(0.,(1-float(n@m))*.5))
    return (abs(chord@(n+m)) <= .20+.10*length*angle_term
            and max(abs(chord@n),abs(chord@m)) <= .10+1.15*length*angle_term)


def project_birth_edge(engine, stack, info, min_span):
    """Sample one unmerged elongated birth by casting from its actual first section."""
    if info.parent_keys:
        return []
    rect = np.array(info.bbox_xy).reshape(2,2)
    if np.linalg.norm(rect[1]-rect[0]) < min_span:
        return []
    px = stack["pixel_mm"]
    origin = stack["origin_xy"]
    lo = np.maximum(0, np.floor((rect[0]-origin)/px).astype(int)-1)
    hi = np.ceil((rect[1]-origin)/px).astype(int)+2
    labels = stack["layer_labels"][info.layer_idx][lo[1]:hi[1],lo[0]:hi[0]]
    cells = np.argwhere(labels == info.label_id)
    if len(cells)<3:
        return []
    xy = origin+(cells[:,::-1]+lo+.5)*px
    centered = xy-xy.mean(axis=0)
    _,_,axes = np.linalg.svd(centered, full_matrices=False)
    along,across = (centered@axes.T).T
    if np.ptp(along) < max(min_span, 3*np.ptp(across)):
        return []
    # Use real occupied pixels rather than interpolating over a slot in the lip.
    bins = np.floor((along-along.min())/.18).astype(int)
    sites = []
    for cell in np.unique(bins):
        ix = np.flatnonzero(bins==cell)
        for i in ix[np.argsort(abs(across[ix]-np.median(across[ix])))]:
            start = np.r_[xy[i],info.z]
            hit = engine.ray_hit_face(start, [0.,0.,-1.], t_min=0., max_dist=stack["dz_mm"]+.0001)
            if hit and engine.tri_normals[hit[1],2] <= -.35:
                start[2] -= hit[0]
                sites.append((float(along[i]),start,engine.tri_normals[hit[1]]))
                break
    return sites


def continuous_birth_edges(candidates, lineage, shell_at, *, min_span=1.2):
    """Ordered samples of connected, elongated lower lips on one emerging skin."""
    if len(candidates) < 3:
        return
    xyz = np.array([c.point for c in candidates])
    graph = [set() for _ in candidates]
    branches = [lineage.get(c.comp_key) for c in candidates]
    shells = [shell_at(c) for c in candidates]
    for a,b in cKDTree(xyz).query_pairs(.66):
        p,q = candidates[a],candidates[b]
        if (shells[a] is None or shells[a] != shells[b] or abs(p.point[2]-q.point[2]) > .25
                or not same_front(p.point,p.normal,branches[a],q.point,q.normal,branches[b])):
            continue
        graph[a].add(b)
        graph[b].add(a)
    seen = set()
    for first in range(len(graph)):
        if first in seen:
            continue
        group, todo = set(), {first}
        while todo:
            i = todo.pop()
            group.add(i)
            todo.update(graph[i]-group)
        seen.update(group)
        if len(group)<3:
            continue
        ids = sorted(group)
        points = xyz[ids,:2]
        centered = points-points.mean(axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        along, across = (centered@axes.T).T
        if np.ptp(along) < max(min_span, 2*np.ptp(across)):
            continue
        order = np.argsort(along,kind="stable")
        yield [(float(along[i]),candidates[ids[i]]) for i in order]


class RetryGrid:
    """Bound failed searches locally. An exhausted cell never counts as covered."""
    def __init__(self,pitch,limit):
        self.pitch,self.limit = pitch,limit
        self.attempts = Counter()

    def take(self,point,branch):
        cell = (branch,*np.floor(point/self.pitch))
        if self.attempts[cell] >= self.limit:
            return False
        self.attempts[cell] += 1
        return True


class FrontAudit:
    """One physical test shared by placement, pruning and the final audit."""
    def __init__(self,engine,surfaces,comps,face_at,span,layer=.03):
        self.layer = layer
        self.engine,self.surfaces,self.face_at = engine,surfaces,face_at
        self.branch = lineages(comps)
        self.span = span
        self.radius = .90*span
        self.retries = RetryGrid(self.radius,2)
        self.faces = {}
        self.bins = defaultdict(list)
        self.count = 0
        self.cache = {}
        self.samples = []

    def reset(self):
        self.count = 0
        self.bins.clear()

    def _continuous(self,p,n,c):
        key = (tuple(p),tuple(n),id(c))
        if key in self.cache:
            return self.cache[key]
        def lookup(q,m):
            site = (tuple(q),tuple(m))
            if site not in self.faces:
                self.faces[site] = self.face_at(q,m)
            return self.faces[site]
        i,j = lookup(p,n),lookup(c.point,c.normal)
        good = False
        if i is not None and j is not None:
            e,s = self.engine,self.surfaces
            if i == j:
                good = True
            elif s.shell_id[i] == s.shell_id[j]:
                # Restrict connectivity to the facing skin along the segment.
                pad = .12+.15*math.dist(p,c.point)
                lo,hi = np.minimum(p,c.point)-pad,np.maximum(p,c.point)+pad
                mean = n+c.normal
                mean /= np.linalg.norm(mean)
                ids = np.unique(e._segment_candidates(lo,hi))
                ids = ids[((e.tri_max[ids]>=lo)&(e.tri_min[ids]<=hi)).all(1)
                          &(s.shell_id[ids]==s.shell_id[i])&(e.tri_normals[ids]@mean>.70)]
                graph = _adjacency(e,ids)
                allowed = set(ids)
                patch = {i}
                pending = [i]
                while pending:
                    u = pending.pop()
                    for v in graph.get(u,()):
                        if v not in patch and v in allowed and e.tri_normals[u]@e.tri_normals[v]>.80:
                            pending.append(v)
                            patch.add(v)
                good = j in patch and _tangent_walk(e.tris[sorted(patch)],mean,p,c.point)
        self.cache[key] = good
        return good

    def witnesses(self,p,n,key,pins):
        for c in pins[self.count:]:
            if (c.spec and c.route_status!="invalid_apex_contact") or c.bridge_verified:
                self.bins[tuple(np.floor(c.point/self.radius))].append(c)
        self.count = len(pins)
        result = set()
        x,y,z = np.floor(p/self.radius)
        for a in (x-1,x,x+1):
            for b in (y-1,y,y+1):
                for d in (z-1,z,z+1):
                    for c in self.bins.get((a,b,d),()):
                        if (c.point[2]<=p[2]+self.layer and math.dist(p,c.point)<=self.radius and
                                same_front(p,n,self.branch.get(key),c.point,c.normal,
                                           self.branch.get(c.comp_key)) and self._continuous(p,n,c)):
                            result.add(id(c))
        return result

    def same_skin_near(self, p, n, key, pins, spacing):
        """Soft density constraint. Route and root checks still test every solid."""
        branch = self.branch.get(key)
        return any(math.dist(p,c.point) < spacing and
                   same_front(p,n,branch,c.point,c.normal,self.branch.get(c.comp_key))
                   and self._continuous(p,n,c) for c in pins)

    def groups(self,pins):
        self.reset()
        return [self.witnesses(p,n,k,pins) for p,n,k in self.samples]

    def report(self,pins):
        groups = self.groups(pins)
        missed = [p.tolist() for (p,_,_),g in zip(self.samples,groups) if not g]
        positions = {id(c):c.point for c in pins}
        distances = [min(math.dist(p,positions[i]) for i in group)
                     for (p,_,_),group in zip(self.samples,groups) if group]
        return dict(target_span_mm=self.span,coverage_radius_mm=self.radius,sample_count=len(groups),
                    max_covered_sample_distance_mm=max(distances,default=None),
                    uncovered_count=len(missed),uncovered_xyz=missed)


def supply_drop(z, supplies, fraction=.35):
    """Compare adjacent 1, 2 and 3 mm bands of newly active effective area."""
    if not supplies:
        return None
    best = None
    for width in (1.,2.,3.):
        prev = sum(a for height,a in supplies if z-2*width < height <= z-width)
        now = sum(a for height,a in supplies if z-width < height <= z)
        if prev > 0 and now < (1-fraction)*prev-1e-10:
            loss = prev*(1-fraction)-now
            if best is None or loss>best["deficit_mm2"]:
                best = dict(window_mm=width, previous_mm2=prev, current_mm2=now,
                            deficit_mm2=loss, drop=1-now/prev)
    return best


def branch_window(z,active,shares,weight,cfg):
    # Only include contacts available on this branch at this plane. A direct
    # bed footprint is a boundary condition, not a newly added pin.
    supplies = [(float(c.point[2]),weight(c)*shares.get(id(c),1.))
                for c in active if not c.plate_area and z-6 < c.point[2] <= z]
    return supply_drop(z,supplies,cfg.supply_drop_fraction)
