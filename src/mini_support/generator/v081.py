"""Geometry and coverage planning for the 0.8.1 generator (millimetres)."""
from dataclasses import dataclass, field
import math
import numpy as np

from .coverage_audit import lineages

RAPID_BIRTH_LAYERS = (1, 2, 3, 4, 5, 6, 8, 12, 16)


def slender_samples(engine):
    """Cache the extra points once per immutable triangle soup, before mask filtering."""
    if hasattr(engine, "_slender_samples"):
        return engine._slender_samples
    edges = np.stack([engine.e1, engine.e2, engine.e2-engine.e1], axis=1)
    lengths = np.linalg.norm(edges, axis=2)
    longest = lengths.max(axis=1)
    area = engine.tri_areas
    ids = np.flatnonzero((area > 1e-6) & (area <= .5) & (longest >= .80)
                         & (longest**2 >= 6*area))
    points, faces = [], []
    for i in ids:
        a, b, c = engine.tris[i, list(((0,1,2), (0,2,1), (1,2,0))[lengths[i].argmax()])]
        axis = b-a
        # The opposite vertex projects inside the longest edge. Interpolate
        # halfway between that edge and the opposite boundary at each station.
        f = np.clip((c-a) @ axis / (axis @ axis), 1e-10, 1-1e-10)
        n = math.ceil(longest[i]/.275)
        s = (np.arange(n)+.5)/n
        w = .5*np.minimum(s/f, (1-s)/(1-f))
        points.append(a+s[:,None]*axis+w[:,None]*(c-a-f*axis))
        faces.append(np.full(n, i, dtype=int))
    engine._slender_samples = ((np.vstack(points), np.concatenate(faces)) if points
                               else (np.empty((0,3)), np.empty(0, int)))
    return engine._slender_samples


def successor(stack, key):
    children, comps = stack["_children"], stack["components"]
    kids = children.get(key, ())
    if not kids:
        return None
    main = max(kids, key=lambda k: comps[k].area_mm2)
    area = comps[main].area_mm2
    if len(comps[main].parent_keys) != 1 or area < .75*sum(comps[k].area_mm2 for k in kids):
        return None
    for side in kids:
        if side == main:
            continue
        while True:
            info = comps[side]
            if (len(info.parent_keys) != 1 or info.area_mm2 > min(.06, .2*area)
                    or info.z-comps[key].z > .150001):
                return None
            branch = children.get(side, ())
            if not branch:
                break
            if len(branch) != 1:
                return None
            side = branch[0]
    return main


def rapid_path(stack, root):
    comps = stack["components"]
    if root not in comps or comps[root].parent_keys:
        return []
    path, early, peak, broad = [], False, 0., False
    k = root
    while k is not None:
        c = comps[k]
        dz = c.z-comps[root].z
        if dz > .600001:
            break
        path.append(k)
        early |= (dz <= .060001 and c.area_mm2 >= .25 or dz <= .150001 and c.area_mm2 >= .60)
        peak = max(peak, c.area_mm2)
        x,y,X,Y = c.bbox_xy
        broad |= c.area_mm2 >= 1.5 and c.area_mm2 >= .58*math.hypot(X-x,Y-y)
        k = successor(stack,k)
    return path if early and broad and peak >= 1.5 and comps[path[-1]].z-comps[root].z >= .119999 else []


def limits(angle):
    if angle <= 25+1e-8:
        return 1.10, .35
    if angle <= 40+1e-8:
        return 1.35, .45
    return 1.80, .60


@dataclass
class Track:
    start: np.ndarray  # free end
    end: np.ndarray
    width: float
    root: tuple
    keys: set
    birth: bool = False
    missed: list = field(default_factory=list)

    @property
    def length(self):
        return float(np.linalg.norm(self.end-self.start))

    @property
    def axis(self):
        return (self.end-self.start)/self.length

    @property
    def angle(self):
        return math.degrees(math.asin(abs(self.axis[2])))

    def station(self, pt):
        delta = pt-self.start
        s = float(delta @ self.axis)
        # A collar at the free end can be wider than the shaft.
        radius = self.width*(.75 if s <= limits(self.angle)[1] else .60)+.045
        if -.15 <= s <= self.length+.15 and np.linalg.norm(delta-s*self.axis) <= radius:
            return min(self.length, max(0., s))
        return None

    def witnesses(self, pins):
        arcs = []
        for pin in pins:
            if pin.comp_key not in self.keys or not (pin.spec or pin.bridge_verified or pin.plate_area):
                continue
            if pin.route_status == "invalid_apex_contact" or getattr(pin,"early_bearing_area",1.) <= 0:
                continue
            s = self.station(pin.point)
            if s is not None:
                arcs.append(s)
        return sorted(arcs)

    def report(self, pins):
        arcs = self.witnesses(pins)
        span, tail = limits(self.angle)
        gap = max(np.diff([0., *arcs, self.length]))
        tip = arcs[0] if arcs else self.length
        reasons = []
        if gap > span+1e-6:
            reasons.append("span")
        if tip > tail+1e-6:
            reasons.append("free_end")
        return dict(root=self.root, birth=self.birth, angle_deg=self.angle, length_mm=self.length, width_mm=self.width,
                    start=self.start.tolist(), end=self.end.tolist(), contacts_mm=arcs,
                    max_gap_mm=float(gap), tail_gap_mm=tip, uncovered_reasons=reasons,
                    failed_goals=self.missed, span_limit_mm=span, tail_limit_mm=tail)

    def goals(self, pins):
        arcs = self.witnesses(pins)
        span, tail = limits(self.angle)
        if not arcs or arcs[0] > tail:
            yield tail*.55
            arcs.insert(0, tail*.55)
        for a,b in zip(arcs, arcs[1:]+[self.length]):
            n = math.ceil((b-a)/span)
            for i in range(1,n):
                yield a+(b-a)*i/n


def fan(axis):
    down = np.array([0.,0.,-1.])
    d = down-(down@axis)*axis
    d /= np.linalg.norm(d)
    side = np.cross(axis,d)
    for deg in (0,15,-15,30,-30,45,-45):
        yield d*math.cos(math.radians(deg))+side*math.sin(math.radians(deg))


def _seeds(stack, engine, branches):
    comps = stack["components"]
    # Independent stems and narrow runs emerging from an existing lineage.
    starts = set(comps)
    links = {}
    for k in comps:
        nxt = successor(stack,k)
        if nxt and max(comps[k].area_mm2, comps[nxt].area_mm2) <= 2.5:
            links[k] = nxt
            starts.discard(nxt)
    for root in sorted(starts):
        seq = []
        k = root
        while k:
            c = comps[k]
            seq.append((*c.centroid_xy,c.z))
            k = links.get(k)
        if len(seq) < 5:
            continue
        pts = np.array(seq)
        for end in range(len(seq)-1, 3, -5):
            sub = pts[max(0,end-18):end+1]
            v = sub[-1]-sub[0]
            if np.linalg.norm(v) < .65 or abs(v[2]) > .767*np.linalg.norm(v):
                continue
            u = v/np.linalg.norm(v)
            if np.max(np.linalg.norm(np.cross(sub-sub[0],u),axis=1)) < .09:
                yield sub.mean(axis=0), u, 50 if not comps[branches[root]].parent_keys else 45

    # A horizontal extension can share every raster label with its host.
    # Probe long mesh generators too, including the third edge of a facet.
    for edge in (engine.e1, engine.e2, engine.e2-engine.e1):
        length = np.linalg.norm(edge,axis=1)
        ids = np.flatnonzero((length >= 1.5) & (abs(edge[:,2]) <= .708*length)
                             & (engine.tri_normals[:,2] < -.35))
        for i in ids:
            n = engine.tri_normals[i]
            p = engine.tri_centroids[i]
            hit = engine.ray_hit_face(p,-n,t_min=.001,max_dist=.93)
            if hit and hit[0] >= .18 and engine.tri_normals[hit[1]]@n < -.75:
                yield p-.5*hit[0]*n, edge[i]/length[i], 45


def _section(engine, center, axis):
    down = next(fan(axis))
    side = np.cross(axis,down)
    radii = []
    for d in (down,-down,side,-side):
        hit = engine.ray_hit_face(center,d,t_min=.0001,max_dist=.65)
        if not hit or engine.tri_normals[hit[1]]@d < .68:
            return None
        radii.append(hit[0])
    a,b,c,d = radii
    width = (a+b+c+d)/2
    if not .20 <= width <= .90 or max(a+b,c+d) > 1.40*min(a+b,c+d):
        return None
    if min(radii) < .20*width:
        return None
    return center+((a-b)*down+(c-d)*side)/2, width


def tracks(stack, engine):
    branches = lineages(stack["components"])
    result = []
    for p,u,max_angle in _seeds(stack,engine,branches):
        if any(r.station(p) is not None and abs(u@r.axis) > .94 for r in result):
            continue
        mid = _section(engine,p,u)
        if not mid:
            continue
        origin,width = mid
        ends = []
        for sign in (-1,1):
            point = origin
            for _ in range(1+int(np.linalg.norm(engine.bbox_max-engine.bbox_min)/.18)):
                nxt = _section(engine,point+sign*.18*u,u)
                if (not nxt or not .75*width <= nxt[1] <= 1.25*width
                        or np.linalg.norm(nxt[0]-point-sign*.18*u) > .075):
                    break
                point = nxt[0]
            ends.append(point)
        length = np.linalg.norm(ends[1]-ends[0])
        if length < 1.08:
            continue
        axis = (ends[1]-ends[0])/length
        if abs(axis[2]) > math.sin(math.radians(max_angle))+1e-6:
            continue
        # Require an exposed cap, never treat a link between two bodies as a tail.
        caps = []
        for point,d in zip(ends,(-axis,axis)):
            hit = engine.ray_hit_face(point,d,t_min=.001,max_dist=.85)
            caps.append(hit[0] if hit and engine.tri_normals[hit[1]]@d > .4 else None)
        if caps == [None,None]:
            continue
        idx = 0 if caps[0] is not None and (caps[1] is None or axis[2]>=0) else 1
        start = ends[idx]+(2*idx-1)*caps[idx]*axis
        end = ends[1-idx]
        r = Track(start,end,float(width),None,set())
        if r.length < 1.8 or r.length < 3*width:
            continue
        if any(old.station((start+end)/2) is not None and abs(old.axis@axis) > .94 for old in result):
            continue
        # Map the swept core and lower skin to actual exposure labels.
        down = next(fan(r.axis))
        for s in np.linspace(0,r.length,math.ceil(r.length/.04)+1):
            for offset in (0,.25,.46):
                q = start+s*r.axis+offset*width*down
                x,y = np.floor((q[:2]-stack["origin_xy"])/stack["pixel_mm"]).astype(int)
                li = np.searchsorted(stack["zs"],q[2])
                if 0 <= x < stack["nx"] and 0 <= y < stack["ny"] and li < len(stack["zs"]):
                    label = stack["layer_labels"][li][y,x]
                    if label:
                        r.keys.add((int(li),int(label)))
        if not r.keys:
            continue
        root = branches[min(r.keys)]
        r.root = root
        lo,hi = min(r.keys)[0],max(r.keys)[0]
        radius_layers = math.ceil(width/stack["dz_mm"])
        r.keys.update(k for k in branches if branches[k]==root and
                      lo-radius_layers <= k[0] <= hi+radius_layers)
        first = stack["components"][root]
        r.birth = bool(not first.parent_keys and root in r.keys and
                   np.linalg.norm(np.array([*first.centroid_xy,first.z])-r.start) <= width)
        if not r.birth and r.angle > 45:
            continue
        result.append(r)
    return result

