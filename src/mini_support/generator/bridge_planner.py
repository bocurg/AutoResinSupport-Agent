"""Explicit double-ended pins. Geometry is always a tuple of writer frusta."""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from ..formats.chitubox_writer import BraceSpec
from .mesh_ops import max_cap_penetration_mm, frustum_intersections
from ..formats.chitubox_writer import build_frustum_triangles
from .birth_footprint import _adjacency, _connected, _edge_inside
from .config import V076Config


@dataclass(frozen=True)
class BentBridge(BraceSpec):
    pieces: tuple = ()


@dataclass(frozen=True)
class Proposal:
    bridge: BentBridge
    host_normal: tuple
    depth: float
    score: float


def native_parts(b):
    """Mirror _materialize_brace at both native length transitions."""
    if isinstance(b, BentBridge):
        return b.pieces
    a, z = np.array(b.p1, float), np.array(b.p2, float)
    length = float(np.linalg.norm(z-a))
    r, s = b.radius, b.radius2 or b.radius
    if b.kind != "mini_bridge" or length < .6:
        return (BraceSpec(b.p1, b.p2, r, s),)
    m = max(1.5*r, 1.5*s, .25)
    if length <= 2.4:
        center = tuple(.5*(a+z))
        return BraceSpec(b.p1, center, r, m), BraceSpec(center, b.p2, m, s)
    delta = (z-a)/length * min(1.2, .35*length)
    u, v = tuple(a+delta), tuple(z-delta)
    return (BraceSpec(b.p1, u, r, m), BraceSpec(u, v, m, m), BraceSpec(v, b.p2, m, s))


def end_views(bridge):
    """Two contact frames. For one piece these view the SAME frustum from either cap."""
    pieces = native_parts(bridge)
    for endpoint in (bridge.p1, bridge.p2):
        for p in pieces:
            if endpoint == p.p1:
                yield np.asarray(p.p1), np.asarray(p.p2), p.radius, p.radius2
                break
            if endpoint == p.p2:
                yield np.asarray(p.p2), np.asarray(p.p1), p.radius2, p.radius
                break
        else:
            raise ValueError("No piece at bridge endpoint")


def epic_diameter(c, *, reliable=False):
    """Upper bound only. A heavy seat also requires an actual printed patch."""
    t = c.eff_thick or 0.
    if (c.rod or c.micro or c.protection_reason or c.surface == "PROTECTED"
            or c.role in ("blade_birth", "blade_seam", "thin_edge") or t < .60):
        return .15 if t < .30 and not reliable else .16
    if c.normal[2] > -.55:
        return .18
    if c.normal[2] > -.70:
        return .22 if t >= .66 else .18
    for d in (.30, .28, .26, .24, .22):
        if t >= 3*d:
            return d
    return .18


def explicit_bridge(a, b, r1, r2, n1, n2, *, bend=0., max_angle=50.):
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = math.dist(a, b)
    # Bound free span in shaft diameters. Long pins also require a load-bearing foot.
    mid = max(.14, r1, r2, length/32)
    if length < .38 or length > 6.1 or mid > .20 or (length > 3.5 and r2 < .12):
        return None
    def part(x, y, r, s):
        return BraceSpec(tuple(x), tuple(y), r, s, kind="brace")
    if bend:
        u, v = a+bend*np.asarray(n1), b+bend*np.asarray(n2)
        span = math.dist(u, v)
        if span < .12:
            return None
        axis = (v-u)/span
        if (axis[2] > -.55 or min(axis@n1, -axis@n2) < math.cos(math.radians(max_angle))-1e-9
                or -n1[2] < .20 or n2[2] < .15 or 2*bend+span > 6.1):
            return None
        pieces = (part(a, u, r1, mid), part(b, v, r2, mid),
                  part(u-.035*axis, v+.035*axis, mid, mid))
    elif length <= .90:
        pieces = (part(a, b, r1, r2),)
    elif length <= 2.4:
        m = .5*(a+b)
        pieces = (part(a, m, r1, mid), part(b, m, r2, mid))
    else:
        d = (b-a)*(min(1.2, .35*length)/length)
        pieces = (part(a, a+d, r1, mid), part(b, b-d, r2, mid),
                  part(a+d, b-d, mid, mid))
    return BentBridge(tuple(a), tuple(b), r1, r2, "mini_bridge", pieces)


def layer_chain(bridge, bed_z, layer):
    """Inscribed coaxial witnesses on all intervening print planes.

    Require projected overlap for adjacent sections, including through bends.
    Each switch of frustum must have a positive shared section at that plane.
    """
    a, b = np.asarray(bridge.p1), np.asarray(bridge.p2)
    low = math.ceil((b[2]-bed_z)/layer-.5)
    high = math.floor((a[2]-bed_z)/layer-.5)
    z = bed_z+(np.arange(low,high+1)+.5)*layer
    if len(z)<2:
        return False
    # Ordered low to high. For a dogleg, the spine overlaps both tapers.
    parts = bridge.pieces
    order = [parts[0]] if len(parts)==1 else [parts[1],*parts[2:],parts[0]]
    centers = np.zeros((len(z),2))
    valid = np.zeros(len(z),bool)
    for p in order:
        x,y = np.asarray(p.p1),np.asarray(p.p2)
        if abs(y[2]-x[2])<1e-9:
            return False
        t = (z-x[2])/(y[2]-x[2])
        where = (t>=0)&(t<=1)
        centers[where] = x[:2]+t[where,None]*(y-x)[:2]
        valid |= where
    if not valid.all():
        return False
    xy = .5*(centers[:-1]+centers[1:])
    def sections(heights):
        inside = np.zeros(len(heights),bool)
        for p in order:
            u = np.subtract(p.p2,p.p1)
            v = np.column_stack((xy,heights))-p.p1
            t = (v@u)/(u@u)
            radius = (p.radius+(p.radius2-p.radius)*t)*math.cos(math.pi/16)-.003
            inside |= ((t>=0)&(t<=1)&(np.linalg.norm(v-t[:,None]*u,axis=1)<radius))
        return inside.all()
    return bool(sections(z[:-1]) and sections(z[1:]))


def _clipped_root(engine, a, b, ra, rb, point, n):
    """Resolve conservative cone-vs-triangle false positives on rolled lips.

    Clip to a slightly expanded copy of the writer frustum. Only exempt
    edge-connected intersections within the root band. Both seats still
    require the independent exact printed-plane and protection audit.
    """
    mesh = np.frombuffer(build_frustum_triangles(a,b,ra+.0001,rb+.0001),
                         "<f4").reshape(-1,3,3).astype(float)
    polys, normals, bounds = frustum_intersections(engine,mesh)
    if not polys or any(engine.tri_normals[i]@n < -.45 or ((poly-point)@n).max()>.012
                        for i,poly in polys.items()):
        return False
    graph = _adjacency(engine,polys)
    return _connected(next(iter(polys)),graph,polys,
                      lambda edge: _edge_inside(edge,normals,bounds)) == set(polys)


def clear_bridge(engine, bridge, normals, depth, gap, arm_gap):
    """Only the incident root gets a contact exemption. Test the entire intervening solid."""
    single = len(bridge.pieces) == 1
    contacts = []
    for (a, b, ra, rb), n in zip(end_views(bridge), normals):
        length = math.dist(a, b)
        if length <= 1e-6:
            return False
        pt = a + depth * n
        contacts.append((pt, n))
        axis = (b - a) / length
        trim = min(.35 / length, .32 if single else .65)
        start = a + trim * (b - a)
        rs = ra + trim * (rb - ra)
        # 1. Zero-gap real solid check along the full piece (only exempting the incident contact plane).
        if (not engine.envelope_clear(a, start, ra, rs, contact=(pt, n))
                and not _clipped_root(engine, a, start, ra, rs, pt, n)):
            return False
        end_solid = b - trim * (b - a) if single else b
        re_solid = rb - trim * (rb - ra) if single else rb
        if not single and not engine.envelope_clear(start, b, rs, rb, contact=(pt, n)):
            return False
        if single and trim < .48:
            if not engine.envelope_clear(start, end_solid, rs, re_solid):
                return False
        # 2. Clearance halo starts once the dilated capsule clears its own contact plane.
        cos_dn = max(.25, float(axis @ n))
        d_safe = (depth + max(ra, rb) + gap) / cos_dn + .008
        t0 = max(trim, d_safe / length)
        if single:
            t1 = 1.0 - t0
            if t1 > t0 + .02:
                r0 = ra + t0 * (rb - ra)
                r1 = ra + t1 * (rb - ra)
                if not engine.envelope_clear(a + t0 * (b - a), a + t1 * (b - a), r0 + gap, r1 + gap):
                    return False
        elif t0 < .98:
            r0 = ra + t0 * (rb - ra)
            if not engine.envelope_clear(a + t0 * (b - a), b, r0 + gap, rb + gap):
                return False
    for piece in bridge.pieces[2:]:
        p1, p2 = np.asarray(piece.p1, float), np.asarray(piece.p2, float)
        if not engine.envelope_clear(p1, p2, piece.radius, piece.radius2):
            return False
        plen = math.dist(p1, p2)
        if plen > 1e-6:
            u = (p2 - p1) / plen
            # Trim clearance halo inward only where the dilated arm sphere overlaps its own contact plane.
            t_lo, t_hi = 0.0, 1.0
            for pt, n in contacts:
                dn = float(u @ n)
                d1 = float((p1 - pt) @ n)
                d2 = float((p2 - pt) @ n)
                need = max(piece.radius, piece.radius2) + arm_gap + .008
                if d1 < need and dn > .15:
                    t_lo = max(t_lo, (need - d1) / (dn * plen))
                if d2 < need and dn < -.15:
                    t_hi = min(t_hi, 1.0 - (need - d2) / (-dn * plen))
            if t_hi > t_lo + .02:
                q1 = p1 + t_lo * (p2 - p1)
                q2 = p1 + t_hi * (p2 - p1)
                if not engine.envelope_clear(q1, q2, piece.radius + arm_gap, piece.radius2 + arm_gap):
                    return False
    return True


def bridge_limits(cfg):
    """Radial allowances at both ends and along the independent shaft."""
    if isinstance(cfg, V076Config) and not cfg.epic:
        return (max(.14, cfg.tip_safe_clearance_mm, cfg.tip_min_hard_clearance_mm),
                max(.15, cfg.arm_safe_clearance_mm))
    return cfg.epic_bridge_gap_mm, cfg.epic_bridge_gap_mm


def _gap_sections(bridge):
    # Fixed intervals make gap bisection monotone. Exclude only the incident
    # root band, never a larger part of the solid as the trial gap increases.
    single = len(bridge.pieces) == 1
    separate_shaft = len(bridge.pieces) > 2
    for name, (a, b, ra, rb) in zip(("top", "foot"), end_views(bridge)):
        start = min(.35 / math.dist(a, b), .32 if single else .65)
        stop = .5 if single else 1.
        yield name, a+start*(b-a), a+stop*(b-a), ra+start*(rb-ra), ra+stop*(rb-ra)
        if not separate_shaft:
            # A continuous frustum or two joined cones still have a middle.
            # Check the central third of the exposed span from both directions.
            inner = stop-(stop-start)/3
            yield "body", a+inner*(b-a), a+stop*(b-a), ra+inner*(rb-ra), ra+stop*(rb-ra)
    for piece in bridge.pieces[2:]:
        yield "body", piece.p1, piece.p2, piece.radius, piece.radius2


def check_clearance(engine, bridge, normals, depth, cfg, *, audit=None):
    """Use the same exact red lines at admission and export. Report lower bounds in mm."""
    tip, arm = bridge_limits(cfg)
    solid = clear_bridge(engine, bridge, normals, depth, tip, arm)
    if not isinstance(cfg, V076Config) or (not solid and audit is None):
        return solid
    failures = []
    if audit is not None:
        audit.update(tip_limit_mm=tip, body_limit_mm=arm, separate_shaft=len(bridge.pieces)>2,
                     solid_clear=bool(solid))
    for name, a, b, ra, rb in _gap_sections(bridge):
        limit = arm if name == "body" else tip
        passed = engine.envelope_clear(a, b, ra+limit, rb+limit)
        if not passed:
            if audit is None:
                return False
            if name not in failures:
                failures.append(name)
        if audit is not None:
            lo, hi = (limit, max(.25, limit)) if passed else (0., limit)
            for _ in range(15):
                mid = (lo+hi)/2
                if engine.envelope_clear(a, b, ra+mid, rb+mid):
                    lo = mid
                else:
                    hi = mid
            key = name+"_gap_mm"
            audit[key] = min(audit.get(key,lo),lo)
    if audit is not None:
        audit["violations"] = failures + ([] if solid else ["connected_solid"])
    return solid and not failures


def directions(n,essential=True):
    yield np.array([0., 0., -1.])
    tangent = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    tangent /= np.linalg.norm(tangent)
    if -.999999 < n[2] <= -.35:
        yield n
    for tilt in ((6, 16, 28, 40, 50) if essential else (6,)):
        t = math.radians(tilt)
        for phi in np.arange(12)*math.pi/6:
            side = tangent*math.cos(phi)+np.cross(n,tangent)*math.sin(phi)
            d = n*math.cos(t)+side*math.sin(t)
            if d[2] <= -.35:
                yield d


def root_pair_clear(first,second,cfg):
    bridge_gap = (max(.28, cfg.visible_min_root_clearance_mm)
                  if isinstance(cfg, V076Config) and not cfg.epic else cfg.epic_foot_clearance_mm)
    def ends(c):
        yield c.point,c.tip_diam/2,bool(c.bridge and c.role=="island")
        if c.bridge:
            yield c.bridge.p2,c.bridge.radius2,True
            yield np.asarray(c.bridge.p2)+np.asarray(c.bridge_normal)*c.penetration_mm,c.bridge.radius2,True
    return all(math.dist(p,q)-r-s >= (bridge_gap if x or y
            else cfg.visible_min_root_clearance_mm)-1e-9
            for p,r,x in ends(first) for q,s,y in ends(second))


def bed_trunk(stack,roots):
    """Bottleneck of direct bed paths. A merge cannot lend its full patch
    to a tiny side branch. Each step requires actual shared solid pixels.
    """
    areas = {k:root[0] for k,root in roots.items()}
    if not areas:
        return areas
    labels = stack["layer_labels"]
    px = stack["pixel_mm"]
    for key,info in stack["components"].items():
        parents = [p for p in info.parent_keys if p in areas]
        if not parents:
            continue
        layer,label = key
        x,y,u,v = np.rint((np.asarray(info.bbox_xy)-np.tile(stack["origin_xy"],2))/px).astype(int)
        current = labels[layer][y:v,x:u]==label
        hits = labels[layer-1][y:v,x:u][current]
        neck = max(min(areas[p],float((hits==p[1]).sum())*px*px) for p in parents)
        if neck>=max(.04,6*px*px):
            areas[key] = neck
    return areas


def host_supports(length,areas,cap,moment,target,bed_section=0.,demand=0.):
    if moment<1. or not all(a>0 for a in areas):
        return False
    if length>3.5:
        return cap>=target and min(areas)>=.012
    return cap>=1. or (cap>0 and demand>0 and bed_section>=target*demand+min(areas))


def cap_fits(a,b,r,depth,n,cfg):
    limit = (min(18.,cfg.epic_micro_departure_deg) if r<=.08 and depth<=.012
             and (not isinstance(cfg, V076Config) or cfg.epic)
             else cfg.visible_max_departure_deg)
    axis = np.subtract(b,a)
    return (axis@n >= math.cos(math.radians(limit))*math.dist(a,b)
            and max_cap_penetration_mm(r,depth,axis,n)<=cfg.visible_max_cap_depth_mm-2e-6)


def plan_bridges(engine, point, normal, diameter, cfg, layer, stats, *, essential=True):
    """Bound exact checks while retaining spatially distinct lower hosts."""
    from itertools import zip_longest
    rows = []
    expanded = isinstance(cfg, V076Config) and cfg.enable_v076_search_expansion
    ordinary = isinstance(cfg, V076Config) and not cfg.epic
    if ordinary:
        maximum = min(.18, cfg.visible_max_tip_diam)
        diameter = min(maximum, diameter)
    max_angle = math.radians(cfg.standoff_max_bend_deg)
    straight = math.cos(math.radians(min(18.,cfg.epic_micro_departure_deg)))
    for d in directions(normal,essential):
        if d@normal < math.cos(max_angle)-1e-8:
            continue
        hit = engine.ray_hit_face(point,d,t_min=.01,max_dist=cfg.bridge_max_mm)
        if not hit or hit[0]<cfg.bridge_min_mm or -d[2]*hit[0]<max(.20,5*layer):
            stats["host_distance"] += 1
            continue
        bot,nb = point+d*hit[0],engine.tri_normals[hit[1]]
        alignment = min(d@normal,-d@nb)
        if nb[2]<.15 or -d@nb < .45:
            stats["direction"] += 1
            continue
        # Penetration slightly rotates a straight centreline. Leave a small
        # angular allowance here and check the actual cap below.
        bends = [0.] if alignment >= straight-.025 else []
        if essential:
            if hit[0]<=.9:
                bends.extend((.10,.14,.24))
            elif expanded and hit[0]<=2.5:
                bends.extend((.14,.24,.42))
            else:
                bends.extend((.24,.42))
        elif not bends:
            bends.append(.14 if hit[0]<.68 else .32)
        if not bends:
            continue
        thickness = engine.effective_thickness(bot, nb) or 0.
        host = .16
        if thickness>=.72 and nb[2]>=.7 and engine.thin_edge_class(bot,nb)=="relief":
            host = next((x for x in (.30,.28,.26,.24) if thickness>=3*x),.16)
        if ordinary:
            host = min(host, maximum)
        if hit[0]>3.5 and host<.24:
            continue
        options = []
        small_foot = min(.16, host)
        grades = dict.fromkeys(((diameter,host),(min(.16,diameter),host),
                                (diameter,small_foot),(min(.16,diameter),small_foot)))
        # Only oblique straight exits need the very shallow last depth.
        depths = (.026,.016,.008,.004) if 0. in bends and alignment<.99 else (.026,.016,.008)
        override = cfg.visible_depth_override
        if ordinary:
            override = min(cfg.visible_edge_depth, override if override is not None else math.inf)
        if expanded and override is not None and .004 <= override <= .026 and override not in depths:
            depths = sorted((*depths, override), reverse=True)
        for depth in depths:
            if override is not None and depth>override:
                continue
            a,b = point-depth*normal, bot-depth*nb
            for bend in bends:
                if bend and depth<.008:
                    continue
                for diam,foot in grades:
                    bridge = explicit_bridge(a,b,diam/2,foot/2,normal,nb,bend=bend,
                                             max_angle=cfg.standoff_max_bend_deg)
                    if bridge is None:
                        continue
                    if not bend and any(not cap_fits(u,v,r,depth,n,cfg)
                            for (u,v,r,_),n in zip(end_views(bridge),(normal,nb))):
                        stats["cap"] += 1
                        continue
                    cost = hit[0]+.15*bool(bend)+.35*(1+d[2])+.3*(1-alignment)
                    # Alternate shaft and contact sizes before exhausting one ray.
                    cost += abs(bend-.35)*.1 + (diameter-diam)*.20 + (.026-depth)*3
                    options.append(Proposal(bridge,tuple(nb),depth,cost))
        if options:
            # Reserve a shallow, narrow fallback per ray before repeating
            # the same large contact at different bend lengths.
            options.sort(key=lambda x:x.score)
            backup = min(options,key=lambda x:(x.bridge.radius+x.bridge.radius2,
                                              abs(x.depth-.016),x.score))
            if backup is not options[0]:
                options.remove(backup)
                options.insert(1,backup)
            rows.append(options)
    # Top-k across different rays first, then alternate depths and diameters.
    rows.sort(key=lambda row:row[0].score)
    if expanded:
        distinct, repeats, feet = [], [], []
        for row in rows:
            foot = row[0].bridge.p2
            if any(math.dist(foot, q) < .25 for q in feet):
                repeats.append(row)
            else:
                feet.append(foot)
                distinct.append(row)
        rows = distinct + repeats
    limit = cfg.epic_bridge_candidates if essential else cfg.epic_aux_candidates
    selected = []
    for group in zip_longest(*rows):
        selected.extend(p for p in group if p is not None)
        if len(selected)>=limit:
            break
    return sorted(selected[:limit],key=lambda p:p.score)


def first_accepted(proposals, accept):
    return next((p for p in proposals if accept(p)), None)
