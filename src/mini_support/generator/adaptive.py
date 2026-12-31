"""DEC-001 local geometry and per-contact limits."""
import math
import numpy as np
from scipy import ndimage


def expanding(area, peak, tilted):
    return (area >= 4 and peak >= 6) or (tilted and area >= 2.5 and peak >= 5)


def policy(c, cfg):
    """Return permitted diameter, center depth and tangent-plane cap limit."""
    if c.bridge:
        return cfg.visible_max_tip_diam, cfg.visible_edge_depth, cfg.visible_max_cap_depth_mm
    if c.rod:
        return cfg.rod_diam, cfg.visible_body_depth, cfg.visible_max_cap_depth_mm
    if c.terminal_birth and c.role == "island":
        return .28, cfg.terminal_depth, cfg.critical_cap_mm
    if c.critical_birth:
        return (.22 if c.role == "birth_ring" else .24), cfg.critical_depth, cfg.critical_cap_mm
    if c.load_critical:
        if cfg.enable_branch_reinforcement:
            return cfg.load_tip_diam, cfg.load_depth, cfg.load_cap_mm
        return .24, cfg.critical_depth, cfg.critical_cap_mm
    if cfg.enable_exposed_overhangs and c.exposed_front:
        if (c.eff_thick or 0.) <= .60 or c.role != "overhang":
            return cfg.thin_edge_tip_diam, cfg.visible_edge_depth, cfg.visible_max_cap_depth_mm
        depth = cfg.exposed_end_depth if c.front_end and c.eff_thick >= 1. else cfg.visible_body_depth
        return cfg.visible_max_tip_diam, depth, cfg.visible_max_cap_depth_mm
    edge = c.role == "thin_edge" or c.tip_diam < cfg.body_tip_diam
    return cfg.visible_max_tip_diam, (cfg.visible_edge_depth if edge else cfg.visible_body_depth), cfg.visible_max_cap_depth_mm


def exposed_grade(c, cfg, *, end):
    """Only called after checking visibility, continuity and blade exclusion."""
    if (not cfg.enable_exposed_overhangs or c.role != "overhang" or c.surface != "VISIBLE"
            or c.rod or c.bridge or c.critical_birth or c.load_critical or c.eff_thick is None):
        return
    c.exposed_front = True
    c.front_end = end and c.eff_thick >= 1.
    c.tip_diam = policy(c, cfg)[0]


def lip_neighbors(engine, point, normal, radius=.23):
    """Retry a blocked sample on its connected skin within one sampling cell."""
    ids = np.unique(engine._segment_candidates(point-radius, point+radius))
    ids = ids[((engine.tri_max[ids] >= point-radius) & (engine.tri_min[ids] <= point+radius)).all(1)]
    if not len(ids):
        return
    for i in ids[engine._contact_patch(ids, point, normal, radius)]:
        q, n = engine.tri_centroids[i], engine.tri_normals[i]
        if (n @ normal >= .98 and .001 < math.dist(point, q) <= radius
                and abs((q-point) @ normal) <= .025):
            yield q, n


def flat_site(engine, c):
    """Check the support footprint and surrounding 0.45 mm for lips and creases."""
    if (c.surface != "VISIBLE" or c.rod or c.role not in ("stability", "overhang")
            or (c.eff_thick or 0) < 1.8 or c.normal[2] > -.88):
        return False
    n, p = c.normal, c.point
    u = np.cross(n, [1.,0.,0.])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    for phi in np.arange(12)*math.pi/6:
        q = p+.5*(math.cos(phi)*u+math.sin(phi)*v)
        hit = engine.ray_hit_face(q+n*.15, -n, t_min=.001, max_dist=.2)
        if not hit or abs(hit[0]-.15) > .045 or engine.tri_normals[hit[1]] @ n < .9781476:
            return False
    return True


def load_site(engine, c, cfg):
    """Validate the disk and a narrow rim, without requiring a flat surrounding ledge."""
    if (c.surface != "VISIBLE" or c.role != "stability" or c.rod or c.bridge
            or c.critical_birth or c.terminal_birth or c.normal[2] > cfg.load_site_nz
            or (c.eff_thick or 0.) < cfg.load_site_thickness_mm):
        return False
    n = c.normal
    u = np.cross(n, [1., 0., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    radius = .5 * cfg.load_tip_diam
    for r, allowed in ((radius, 0), (radius + .06, 3)):
        missing = []
        for phi in np.arange(12)*math.pi/6:
            q = c.point + r*(math.cos(phi)*u + math.sin(phi)*v)
            hit = engine.ray_hit_face(q+n*.15, -n, t_min=.001, max_dist=.20)
            absent = (not hit or abs(hit[0]-.15) > .035+1e-9
                      or engine.tri_normals[hit[1]] @ n <= 0)
            if absent and not allowed:
                return False
            missing.append(absent)
        if sum(missing) > allowed:
            return False
    return True


def load_samples(engine, low, high, cfg):
    """Sample large facets by physical pitch within the expansion window only."""
    ids = np.flatnonzero((engine.tri_min[:,2] <= high) & (engine.tri_max[:,2] >= low)
                         & (engine.tri_normals[:,2] <= cfg.load_site_nz)
                         & (engine.tri_areas > 1e-6))
    if not len(ids):
        return
    points = [engine.tri_centroids[ids]]
    faces = [ids]
    for i in ids[engine.tri_areas[ids] > .01]:
        count = min(200, int(max(np.linalg.norm(engine.e1[i]),np.linalg.norm(engine.e2[i]))/.10)+1)
        a, b = np.tril_indices(count)
        q = engine.v0[i]+((a-b+.33)[:,None]*engine.e1[i]+(b+.33)[:,None]*engine.e2[i])/count
        points.append(q)
        faces.append(np.full(len(q),i))
    points, faces = np.concatenate(points), np.concatenate(faces)
    keep = np.flatnonzero((points[:,2] >= low) & (points[:,2] <= high))
    indices = np.unique(np.floor(points[keep]/.075),axis=0,return_index=True)[1]
    keep = keep[indices]
    for j in keep[np.argsort(points[keep,2],kind="stable")]:
        yield points[j], engine.tri_normals[faces[j]]


def faceted(points, normals):
    """Require two extended planar patches with a distinct change of slope."""
    if len(points) < 12:
        return False
    groups = {}
    for i, n in enumerate(normals):
        groups.setdefault(tuple(np.rint(n*100)), []).append(i)
    patches = []
    for ids in groups.values():
        if len(ids) < 6:
            continue
        q, n = points[ids], normals[ids[0]]
        # Parallel steps can be on different planes. Test each plane separately.
        offsets = np.rint((q @ n) / .05)
        for offset in np.unique(offsets):
            plane = q[offsets == offset]
            if len(plane) >= 6 and np.linalg.norm(np.ptp(plane, axis=0)) >= 1.:
                if any(other @ n < .96 for other in patches):
                    return True
                patches.append(n)
                break
    return False


def heavy_visible_branch(area, peak, hidden_ratio, deficit_mm, projected, cfg):
    return (peak >= cfg.load_min_peak_mm2
            and (peak-area >= cfg.load_min_growth_mm2 or peak >= cfg.load_min_growth_ratio*area)
            and hidden_ratio < cfg.load_hidden_ratio
            and (deficit_mm >= cfg.load_deficit_mm or projected < .75))


def load_windows(comps, capacity, dz, cfg):
    """Follow dominant connected paths. A small tributary cannot borrow a large sibling's peak.

    capacity maps each slice key to (current ratio, hidden ratio, demand).
    Each qualified branch gets an early anchor window and downstream flank coverage.
    """
    successor = {}
    for key, info in comps.items():
        if info.parent_keys:
            parent = max(info.parent_keys, key=lambda k: comps[k].area_mm2)
            if parent not in successor or comps[successor[parent]].area_mm2 < info.area_mm2:
                successor[parent] = key
    roots = sorted(set(comps)-set(successor.values()))
    steps = max(1, math.floor(cfg.load_window_mm/dz + 1e-9))
    for root in roots:
        chain = [root]
        while chain[-1] in successor:
            chain.append(successor[chain[-1]])
        if max(comps[k].area_mm2 for k in chain) < cfg.load_min_peak_mm2:
            continue
        deficit = 0.
        for i, key in enumerate(chain):
            cap, hidden, demand = capacity[key]
            deficit = deficit+dz if cap < .85 and hidden < cfg.load_hidden_ratio else 0.
            ahead = chain[i:i+steps+1]
            peak = max(ahead, key=lambda k: comps[k].area_mm2)
            projected = cap*demand/max(capacity[peak][2], 1e-12)
            if not heavy_visible_branch(comps[key].area_mm2, comps[peak].area_mm2,
                                        hidden, deficit, projected, cfg):
                continue
            start = max(0, i-steps)
            # Don't reach backwards across an already supported section.
            for j in range(i-1, start-1, -1):
                if capacity[chain[j]][1] >= cfg.load_hidden_ratio:
                    start = j+1
                    break
            # End local coverage once the connected branch gains its own
            # hidden load path. Never extend it through the rest of the part.
            end = next((j for j in range(i+1, len(chain))
                        if capacity[chain[j]][1] >= cfg.load_hidden_ratio), len(chain))
            window = chain[start:min(i+steps+1, end)]
            if peak in window:
                yield window, chain[start:end], peak
            break


def budget(deficit, gain=.019):
    return min(8, max(2, math.ceil(deficit/gain)))


def continuous_front(stack, pt, expansion=False):
    """Connected physical span in a local window, independent of stack resolution."""
    px, dz = stack["pixel_mm"], stack["dz_mm"]
    x,y = np.floor((pt[:2]-stack["origin_xy"])/px).astype(int)
    z = int(np.searchsorted(stack["zs"],pt[2]))
    r,h = math.ceil(1.3/px), math.ceil(.42/dz)
    lo = np.maximum([z-h,y-r,x-r],0)
    a,b,d = lo
    block = stack["overhang_front_3d"][a:z+h+1,b:y+r+1,d:x+r+1]
    if expansion and a > 0:
        # A slowly rolling lip can advance by less than the stack dilation
        # radius on every layer. Check the connected newly exposed strip.
        solid = stack["solid_3d"]
        region = solid[a:z+h+1,b:y+r+1,d:x+r+1]
        block = region & ~solid[a-1,b:y+r+1,d:x+r+1]
    labels,_ = ndimage.label(block, np.ones((3,3,3)))
    center = [z,y,x]-lo
    for k in np.unique(labels[tuple(slice(max(0,t-1),t+2) for t in center)]):
        if k and np.linalg.norm(np.ptp(np.argwhere(labels==k)[:,1:],axis=0))*px >= .85:
            return True
    return False


def local_neighbor(engine, origin, anchor, dz=.03):
    """Require actual solid overlap from the older tip to the first new slice."""
    delta = origin[2]-anchor[2]
    if not (0 <= delta <= .18+1e-8 and math.dist(origin,anchor) <= .45):
        return False
    px, size = .015, 101
    base = np.asarray(origin[:2])-size*px/2
    ix,iy = np.floor((anchor[:2]-base)/px).astype(int)
    prev = np.zeros((size,size),bool)
    prev[iy,ix] = True
    for i in range(int(math.floor(delta/dz+1e-8))+1):
        z = anchor[2]+(i+1)*dz
        mask = engine.rasterize_slice(z,base,px,size,size)
        labels,_ = ndimage.label(mask)
        overlap = labels[prev & mask]
        if not overlap.size:
            return False
        prev = np.isin(labels,np.unique(overlap))
        if z >= origin[2]+1e-8:
            return bool(prev[size//2,size//2])
    return False


def connected_host(engine, stack, point, verified, dz):
    # Prove the first fine slice intersects an older load path. Walk
    # backwards to the preceding coarse sample without crossing any gap.
    px, size = .02, 151
    base = point[:2]-size*px/2
    li = int(np.searchsorted(stack["zs"],point[2]-dz/2,side="right"))-1
    if li < 0:
        return False
    z = point[2]+dz/2
    prev = np.zeros((size,size),bool)
    prev[size//2,size//2] = True
    for _ in range(3+math.ceil(stack["dz_mm"]/dz)):
        mask = engine.rasterize_slice(z,base,px,size,size)
        labels,_ = ndimage.label(mask)
        linked = np.unique(labels[prev & mask])
        if not linked.size:
            return False
        prev = np.isin(labels,linked)
        if z <= stack["zs"][li]+1e-8:
            iy,ix = np.nonzero(prev)
            q = base+(np.column_stack([ix,iy])+.5)*px
            x,y = np.floor((q-stack["origin_xy"])/stack["pixel_mm"]).astype(int).T
            valid = (x>=0)&(y>=0)&(x<stack["nx"])&(y<stack["ny"])
            hosts = stack["layer_labels"][li][y[valid],x[valid]]
            return any((li,int(k)) in verified and np.sum(hosts==k)>=9 for k in np.unique(hosts) if k)
        z = max(z-dz,stack["zs"][li])
    return False


def nominal_floor(area):
    # Pilot reserve for branches with sustained under-capacity. Increase
    # the fraction on broad cuts, then taper demand after the knee.
    effective = min(area, 220.)
    return effective*min(.0205, .012+.00008*max(0.,effective-90))
