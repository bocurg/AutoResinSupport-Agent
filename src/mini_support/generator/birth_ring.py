"""Fine local island tracking and progressively available edge contacts."""
import numpy as np
from scipy import ndimage


BIRTH_LAYERS = (1, 2, 3, 4)
RING_LAYERS = (6, 16, 25, 33, 41, 50)


def edge_windows(engine, point, print_layer_mm, *, layers=RING_LAYERS):
    px, size = .05, 241
    origin = point[:2]-size*px/2
    faces = np.unique(engine._segment_candidates(
        np.array([engine.bbox_min[0], origin[1], point[2]]),
        np.array([engine.bbox_max[0], origin[1]+size*px, point[2]+max(layers)*print_layer_mm])))
    previous = np.zeros((size,size), bool)
    previous[size//2,size//2] = True
    down = np.array([0.,0.,-1.])
    peak = 0.
    for layer in range(1, max(layers)+1):
        z = point[2]+print_layer_mm*layer
        mask = engine.rasterize_slice(z,origin,px,size,size,face_ids=faces)
        labels, _ = ndimage.label(mask,np.ones((3,3)))
        linked = np.unique(labels[ndimage.binary_dilation(previous)&mask])
        if not len(linked):
            if layer > 2:
                break
            continue
        previous = np.isin(labels,linked)
        peak = max(peak,float(previous.sum()*px**2))
        if layer not in layers:
            continue
        dist = ndimage.distance_transform_edt(previous)*px
        margin = min(.35,dist.max()*.65)
        y,x = np.nonzero((dist>=margin)&(dist<margin+px))
        xy = origin+(np.c_[x,y]+.5)*px
        if not len(xy):
            continue
        # Retain the extremum in each angular direction.
        theta = np.arange(24)*np.pi/12
        ids = np.unique(np.argmax(xy@np.array([np.cos(theta),np.sin(theta)]),axis=0))
        options = []
        for pos in xy[ids]:
            start = np.r_[pos,z]
            hit = engine.ray_hit_face(start,down,t_min=0,max_dist=print_layer_mm*(layer+1))
            if hit is not None:
                d,face = hit
                if engine.tri_normals[face,2] < -.2:
                    hit_point = start+d*down
                    if hit_point[2] >= point[2]-1e-6:
                        options.append((hit_point,engine.tri_normals[face]))
        yield layer, peak, options


def _blade_samples(mask, xy, axis, px, origin, margin):
    dist = ndimage.distance_transform_edt(mask) * px
    theta = np.arange(24) * np.pi / 12
    normal = np.array([-axis[1], axis[0]])
    directions = np.vstack((np.c_[np.cos(theta), np.sin(theta)], axis, -axis,
                            [s * axis + t * normal for s in (-1, 1) for t in (-.5, .5)]))
    for inset in dict.fromkeys((margin, min(.22, float(dist.max()) * .50))):
        y, x = np.nonzero((dist >= inset) & (dist < inset + px))
        points = origin + (np.c_[x, y] + .5) * px
        if not len(points):
            continue
        # Sample both sloping flanks too, including non-convex silhouettes.
        ids = set(np.argmax(points @ directions.T, axis=0).tolist())
        along = (points - xy) @ axis
        across = (points - xy) @ normal
        for end in (along.min(), along.max()):
            for f in (.6, .8):
                for sign in (-1, 1):
                    ids.add(int(np.argmax(sign * across - 2 * abs(along - f * end))))
        yield from points[sorted(ids)]


def blade_windows(engine, point, print_layer_mm, cfg):
    """Track one strict birth component. A merge, split or gap ends the track."""
    px, size = .05, 161
    point = np.asarray(point, float)
    origin = point[:2] - size * px / 2
    heights = (.30, .45, .60, .75, .90, 1.05)
    layers = {max(1, round(h / print_layer_mm)) for h in heights}
    # Keep the entire X scanline for even/odd fill, clipping only in Y and Z.
    ids = np.unique(engine._segment_candidates(
        np.array([engine.bbox_min[0], origin[1], point[2]]),
        np.array([engine.bbox_max[0], origin[1] + size * px,
                  point[2] + max(layers) * print_layer_mm])))
    previous = last_mask = None
    down = np.array([0., 0., -1.])
    for layer in range(1, max(layers) + 1):
        dz = layer * print_layer_mm
        z = point[2] + dz
        mask = engine.rasterize_slice(z, origin, px, size, size, face_ids=ids)
        labels, _ = ndimage.label(mask)
        if previous is None:
            label = labels[size // 2, size // 2]
            if not label:
                return
        else:
            linked = np.unique(labels[previous & mask])
            if len(linked) != 1:
                return
            label = linked[0]
        branch = labels == label
        if previous is not None and (branch & last_mask & ~previous).any():
            return
        if branch[[0, -1], :].any() or branch[:, [0, -1]].any():
            return
        previous, last_mask = branch, mask
        if layer not in layers:
            continue
        coords = np.argwhere(branch)[:, ::-1] * px - (size // 2) * px
        if len(coords) < 3:
            continue
        values, vectors = np.linalg.eigh(np.cov(coords.T))
        axis = vectors[:, -1]
        proj = coords @ axis
        aspect = float(np.sqrt(values[-1] / max(values[0], 1e-9)))
        options = []
        for pos in _blade_samples(branch, point[:2], axis, px, origin, cfg.blade_sample_margin_mm):
            start = np.r_[pos, z]
            hit = engine.ray_hit_face(start, down, t_min=0., max_dist=dz + 1e-6)
            if hit is None or engine.tri_normals[hit[1], 2] >= -.2:
                continue
            pt = start + down * hit[0]
            actual = float(pt[2] - point[2])
            if actual >= -1e-6:
                options.append((pt, engine.tri_normals[hit[1]], actual))
        yield dict(dz=dz, area=len(coords) * px**2,
                   diag=float(np.linalg.norm(np.ptp(coords, axis=0) + px)),
                   axis=axis, aspect=aspect, lo=float(proj.min()), hi=float(proj.max()),
                   options=options)


def blade_shape(windows, cfg, pitch):
    """Use only independent observations near 0.60 and 1.00 mm."""
    early = next((w for w in windows if abs(w["dz"] - .60) <= pitch * .51), None)
    late = windows[-1] if windows else None
    if (not early or late["dz"] < max(cfg.blade_min_independent_dz_mm, .90) - pitch * .51
            or early["area"] < .45 or early["diag"] < 1.35 or early["aspect"] < cfg.blade_min_aspect
            or not 1. <= late["area"] <= 3.9 or late["diag"] < 2.
            or late["area"] < 1.50 * early["area"]):
        return None
    left, right = -early["lo"], early["hi"]
    if min(left, right) >= cfg.blade_min_wing_mm:
        return "V", early["axis"], (-1, 1)
    if max(left, right) >= 1.:
        return "eccentric", early["axis"], (1 if right > left else -1,)
    return None


def blade_ridge(engine, stack, origin, axis, side, start):
    """Walk the outward rim on successive sections of one blade wing."""
    point = np.asarray(start)
    axis = np.asarray(axis)*side
    pitch = stack["pixel_mm"]
    down = np.array([0., 0., -1.])
    step = max(1, round(.22/stack["dz_mm"]))
    radius = round(1.15/pitch)
    first = int(np.searchsorted(stack["zs"], point[2])) + step
    missed = 0
    for li in range(first, len(stack["zs"]), step):
        z = stack["zs"][li]
        x, y = np.floor((point[:2]-stack["origin_xy"])/pitch).astype(int)
        x0, y0 = max(0, x-radius), max(0, y-radius)
        patch = stack["layer_labels"][li][y0:y+radius+1, x0:x+radius+1]
        label = patch[y-y0, x-x0]
        if not label or z-point[2] > 1.1:
            break
        region = patch == label
        # Stay inside the edge but allow one-pixel razor tips.
        core = ndimage.binary_erosion(region)
        yy, xx = np.nonzero(core if core.any() else region)
        xy = stack["origin_xy"]+(np.column_stack((xx+x0, yy+y0))+.5)*pitch
        delta = xy-point[:2]
        order = np.argsort(.42*np.linalg.norm(delta, axis=1)-delta@axis)
        for i in order[:10]:
            if delta[i] @ axis < -.03 or np.linalg.norm(delta[i]) > .83:
                continue
            center = np.r_[xy[i], z]
            hit = engine.ray_hit_face(center, down, t_min=0., max_dist=z-point[2]+.02)
            if hit is None or engine.tri_normals[hit[1], 2] >= -.20:
                continue
            pt = center + hit[0]*down
            if pt[2] < point[2]+.04 or np.linalg.norm(pt-point) > 1.:
                continue
            point = pt
            missed = 0
            yield point, engine.tri_normals[hit[1]]
            break
        else:
            missed += 1
            if missed >= 3:
                return


def blade_seam(points, contacts, max_gap=1.80):
    """Project actual contacts onto a sampled ridge, returning open arc intervals."""
    from scipy.spatial import cKDTree
    points = np.asarray(points)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    marks = {0., float(arc[-1])}
    if len(contacts):
        distances, indices = cKDTree(points).query(contacts)
        marks.update(float(arc[i]) for d, i in zip(distances, indices) if d <= .45)
    ordered = sorted(marks)
    gaps = [(a, b) for a, b in zip(ordered, ordered[1:])]
    targets = []
    for a, b in gaps:
        if b-a > max_gap:
            count = int(np.ceil((b-a)/max_gap))
            for goal in np.linspace(a, b, count+1)[1:-1]:
                targets.append([int(i) for i in np.argsort(abs(arc-goal)) if abs(arc[i]-goal) < .55])
    return targets, max((b-a for a, b in gaps), default=0.)
