"""DEC-003 geometry shared by routing, strengthening and pre-export audits."""
from collections import defaultdict
import math

from ..formats.chitubox_writer import SupportPath


def standoff_bend_angle_deg(contact, bend, knee):
    if bend is None:
        return 0.
    u, v = _diff(bend, contact), _diff(knee, bend)
    den = math.sqrt(_dot(u, u)*_dot(v, v))
    if den <= 1e-12:
        raise ValueError("Degenerate standoff")
    return math.degrees(math.acos(max(-1., min(1., _dot(u, v)/den))))


def arm_geometry(sp, cfg):
    start = SupportPath.resolve(sp).arm_start
    if start is None:
        return None
    k = sp.knee_xyz
    xy = math.dist(start[:2], k[:2])
    dz = float(start[2] - k[2])
    length = math.hypot(xy, dz)
    angle = math.degrees(math.atan2(dz, xy))
    short = length <= cfg.arm_short_length_mm
    minimum = cfg.arm_short_min_elevation_deg if short else cfg.arm_min_elevation_deg
    return dict(xy=xy, dz=dz, length=length, angle=angle, short=short,
                overreach=xy > cfg.arm_max_xy_mm, low=dz <= 0 or angle < minimum,
                arm_start=start, knee=k)


def arm_valid(sp, cfg, rejects=None):
    if cfg.standoff_max_bend_deg < 180 and sp.standoff_xyz is not None:
        SupportPath.resolve(sp)
        if standoff_bend_angle_deg(sp.contact_xyz, sp.standoff_xyz, sp.knee_xyz) > cfg.standoff_max_bend_deg:
            if rejects is not None:
                rejects["reject_bend"] = rejects.get("reject_bend", 0) + 1
            return False
    if not cfg.enable_arm_limits:
        return True
    arm = arm_geometry(sp, cfg)
    if not arm:
        return True
    for flag, key in (("low", "reject_arm_angle"), ("overreach", "reject_arm_xy")):
        if arm[flag] and rejects is not None:
            rejects[key] = rejects.get(key, 0) + 1
    return not (arm["low"] or arm["overreach"])


def arm_audit(specs, owners, free, cfg):
    arms, singles = [], []
    for i, sp in enumerate(specs):
        arm = arm_geometry(sp, cfg)
        if arm is None:
            a, k = sp.contact_xyz, sp.knee_xyz
            singles.append(math.degrees(math.atan2(a[2]-k[2], math.dist(a[:2], k[:2]))))
            continue
        c = owners[i]
        arms.append(dict(arm, support_id=i, role=c.role, island_id=c.island_id,
                         free_height=free[i]))
    return dict(
        arm_max_xy_mm=max((a["xy"] for a in arms), default=0.),
        arm_min_angle_deg=min((a["angle"] for a in arms if not a["short"]), default=None),
        short_arm_min_angle_deg=min((a["angle"] for a in arms if a["short"]), default=None),
        single_min_angle_deg=min(singles, default=None),
        arm_max_length_mm=max((a["length"] for a in arms), default=0.),
        arm_overreach_count=sum(a["overreach"] for a in arms),
        arm_low_angle_count=sum(a["low"] for a in arms),
        arm_over_8mm_count=sum(a["length"] > 8 for a in arms),
        arm_over_10mm_count=sum(a["length"] > 10 for a in arms),
        unbraced_long_arm_count=sum(a["length"] > 5 and a["free_height"] >= 15 for a in arms),
        arm_exceptions=[a for a in arms if a["overreach"] or a["low"]
                        or a["length"] > cfg.arm_review_length_mm
                        or (a["length"] > 5 and a["free_height"] >= 15)])


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _diff(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


class Member:
    """Conservative swept spheres with linearly varying radius, including both ends."""
    def __init__(self, a, b, r, end=None):
        self.a, self.b = tuple(map(float, a)), tuple(map(float, b))
        self.r = float(r)
        self.dr = float(end if end is not None else r) - self.r
        self.v = _diff(self.b, self.a)
        self.q = _dot(self.v, self.v) - self.dr**2
        pad = max(self.r, self.r + self.dr)
        self.lo = tuple(min(x, y)-pad for x, y in zip(a, b))
        self.hi = tuple(max(x, y)+pad for x, y in zip(a, b))

    def hits(self, other, gap=0.):
        for i in range(3):
            if self.lo[i] > other.hi[i]+gap or other.lo[i] > self.hi[i]+gap:
                return False
        # Minimize |w + s*u - t*v|^2 - (r + s*dr + t*dr2)^2
        # on the unit square: four edges and any interior minimum.
        w = _diff(self.a, other.a)
        r = self.r + other.r + gap
        a, b = self.q, other.q
        c = -_dot(self.v, other.v) - self.dr*other.dr
        d = _dot(w, self.v) - r*self.dr
        e = -_dot(w, other.v) - r*other.dr
        f = _dot(w, w) - r*r

        def edge(q, p, k):
            return min(k, k+q+2*p) < 0 or (-q < p < 0 and k*q < p*p)

        if (edge(a, d, f) or edge(a, d+c, f+b+2*e)
                or edge(b, e, f) or edge(b, e+c, f+a+2*d)):
            return True
        det = a*b-c*c
        if a <= 0 or det <= 0:
            return False
        s, t = (c*e-b*d)/det, (c*d-a*e)/det
        return 0 < s < 1 and 0 < t < 1 and f+d*s+e*t < 0


def foundation_clear(engine, sp):
    """Use the same template footprint for a new, rerouted or upgraded column."""
    bed = engine.plate_context
    k = sp.knee_xyz
    if (k[2] < bed.knee_min_z or sp.base_z is None or abs(sp.base_z-bed.base_z) > 1e-6):
        return False
    top = sp.base_top_radius if sp.base_top_radius is not None else sp.pillar_radius
    return bed.clear(engine, k[:2], sp.base_bot_radius, top)


def members(sp, base=None):
    path = SupportPath.resolve(sp)
    k, r = sp.knee_xyz, sp.pillar_radius
    bottom = sp.base_z if sp.base_z is not None else base
    result = [Member(k, (*k[:2], bottom+1.), r), Member(k, k, r*1.04),
              Member(sp.contact_xyz, path.tip_end, sp.tip_radius, path.neck)]
    if path.arm_start is not None:
        result.append(Member(path.arm_start, k, path.neck, sp.tip_upper_radius))
    return result


def bridge_member(b):
    return Member(b.p1, b.p2, max(.25, 1.5*b.radius, 1.5*(b.radius2 or b.radius)))


class SupportIndex:
    """XY grid for incremental pillar-gap and complete 3D member queries."""
    def __init__(self):
        self.cells = defaultdict(set)
        self.parts = {}
        self.guards = set()

    @staticmethod
    def cells_for(m, pad=0.):
        for x in range(math.floor((m.lo[0]-pad)/3), math.floor((m.hi[0]+pad)/3)+1):
            for y in range(math.floor((m.lo[1]-pad)/3), math.floor((m.hi[1]+pad)/3)+1):
                yield x, y

    def put(self, i, parts, guard=False):
        for m in self.parts.get(i, ()):
            for key in self.cells_for(m):
                self.cells[key].discard(i)
        self.parts[i] = parts
        if guard:
            self.guards.add(i)
        for m in parts:
            for key in self.cells_for(m):
                self.cells[key].add(i)

    def near(self, m, pad=0.):
        return set().union(*(self.cells.get(key, ()) for key in self.cells_for(m, pad)))

    def gap(self, knee, radius, preferred):
        probe = Member(knee, knee, radius)
        return min((math.dist(knee[:2], self.parts[i][0].a[:2])-radius-self.parts[i][0].r
                    for i in self.near(probe, preferred) if i >= 0), default=math.inf)

    def conflicts(self, parts, skip=None, *, guards_only=False, gap=0.):
        for m in parts:
            for i in self.near(m, gap):
                if i == skip or (guards_only and i not in self.guards):
                    continue
                if any(m.hits(other, gap) for other in self.parts[i]):
                    return True
        return False


def pillar_clusters(parts, cfg):
    """Connected sets of reliable shaft overlaps, with actual shared Z intervals."""
    from scipy.spatial import cKDTree
    graph = [dict() for _ in parts]
    pairs = []
    if parts:
        shafts = [p[0] for p in parts]
        tree = cKDTree([m.a[:2] for m in shafts])
        for i, j in sorted(tree.query_pairs(2*max(m.r for m in shafts))):
            a, b = shafts[i], shafts[j]
            lo, hi = max(a.b[2], b.b[2]), min(a.a[2], b.a[2])
            d = math.dist(a.a[:2], b.a[:2])
            if hi <= lo or d >= a.r+b.r:
                continue
            pairs.append((i, j))
            if (cfg.enable_structural_clusters and hi-lo >= cfg.cluster_min_height_mm
                    and d + cfg.cluster_min_overlap_mm <= (a.r+b.r)*math.cos(math.pi/16)):
                graph[i][j] = graph[j][i] = (lo, hi)
    groups = {}
    owner = {}
    for i in range(len(parts)):
        if i in owner:
            continue
        pending = [i]
        group = groups[i] = []
        while pending:
            k = pending.pop()
            if k not in owner:
                owner[k] = i
                group.append(k)
                pending.extend(graph[k])
    return groups, owner, graph, pairs


def free_spans(parts, graph, links, *, intervals=False):
    """Transmit each brace constraint only through welds present at its actual Z."""
    marks = [[p[0].b[2], p[0].a[2]] for p in parts]
    for i, j, rod in links:
        for node, z in ((i, rod.a[2]), (j, rod.b[2])):
            queue, seen = [node], set()
            while queue:
                k = queue.pop()
                if k in seen:
                    continue
                seen.add(k)
                marks[k].append(z)
                queue.extend(u for u, (lo, hi) in graph[k].items() if lo <= z <= hi)
    spans = []
    for heights in marks:
        heights.sort()
        lo, hi = max(zip(heights, heights[1:]), key=lambda pair: pair[1]-pair[0])
        spans.append((lo, hi) if intervals else hi-lo)
    return spans


def third_pillar(rod, i, j, parts, graph, nearby, gap):
    for k in nearby:
        if k < 0 or k in (i, j):
            continue
        shaft, ball = parts[k][:2]
        if not (rod.hits(shaft, gap) or rod.hits(ball, gap)):
            continue
        # A joint may touch a directly fused neighbour on its inward side.
        # Never exempt the entire transitive cluster or an intervening column.
        for node, end, far in ((i, rod.a, rod.b), (j, rod.b, rod.a)):
            if k in graph[node]:
                lo, hi = graph[node][k]
                along = sum((shaft.a[d]-end[d])*(far[d]-end[d]) for d in (0, 1))
                if lo <= end[2] <= hi and along <= 0:
                    break
        else:
            return True
    return False


def interference(a, b, welded):
    """Shared knee joints are intentional only inside a directly welded shaft pair."""
    for u, m in enumerate(a):
        for v, n in enumerate(b):
            if not m.hits(n):
                continue
            if welded:
                if u < 2 and v < 2:
                    continue
                # The end cap itself must touch the joint. A passing arm gets
                # no exemption just because its column is in the same cluster.
                def at_knee(p, part):
                    return part.b == p[0].a

                if u >= 2 and v < 2 and at_knee(a, m) and n.hits(a[1]):
                    continue
                if v >= 2 and u < 2 and at_knee(b, n) and m.hits(b[1]):
                    continue
                if u >= 2 and v >= 2 and at_knee(a, m) and at_knee(b, n) and a[1].hits(b[1]):
                    continue
            return u, v
    return None


def support_interferences(index, graph):
    out = []
    for i, parts in index.parts.items():
        nearby = set().union(*(index.near(m) for m in parts))
        for j in sorted(nearby):
            if j >= i:
                continue
            hit = interference(parts, index.parts[j], j >= 0 and j in graph[i])
            if hit is not None:
                out.append(dict(supports=[i, j], members=hit))
    return out
