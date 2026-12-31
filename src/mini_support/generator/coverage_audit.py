"""Branch-local support witnesses and trailing supply windows for v0.7.4."""
from collections import Counter,defaultdict
import math
import numpy as np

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
