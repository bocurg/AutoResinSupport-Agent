"""C1 birth-site proposals. Only the final writer geometry can certify a seat."""
import math

import numpy as np
from scipy import ndimage

from .contact_proof import print_plane


PITCH = .003
SIZE = 321  # +/- 0.48 mm around the original birth


def _pixels(mask, radius):
    """Sample the interior, thin ridges and rim with bounded spatial suppression."""
    margin = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * PITCH
    ridge = (margin == ndimage.maximum_filter(margin, size=5)) & (margin <= .04)
    y, x = np.ogrid[:SIZE, :SIZE]
    # Also sample just inside the rim where a full cap can clear a vertical wall.
    rim = margin * (margin <= radius + 2*PITCH)
    for field, limit, spacing in ((margin.copy(), 16, .06),
                                  (margin * ridge, 8, .06),
                                  (rim, 16, .08),
                                  (margin * (margin <= .012), 8, .12)):
        for _ in range(limit):
            j, i = np.unravel_index(field.argmax(), field.shape)
            if field[j, i] <= 0:
                break
            yield i, j, margin[j, i]
            gap = max(spacing, min(.16, margin[j, i]))
            field[(x-i)**2 + (y-j)**2 < (gap/PITCH)**2] = 0.


def _nearest(engine, ids, seed, reach):
    """Closest point on a local downward facet, including its edges."""
    near = ids[((engine.tri_min[ids] <= seed+reach) & (engine.tri_max[ids] >= seed-reach)).all(1)]
    if not len(near):
        return None
    tri, n = engine.tris[near], engine.tri_normals[near]
    edges = np.roll(tri, -1, axis=1) - tri
    offset = seed - tri
    inside = (np.sum(np.cross(edges, offset) * n[:, None], axis=2) >= 0).all(1)
    # Orthogonal projection inside a facet, otherwise clamp to the nearest edge.
    q = seed - np.sum(offset[:, 0]*n, axis=1)[:, None]*n
    t = np.sum(offset*edges, axis=2) / np.maximum(1e-24, np.sum(edges**2, axis=2))
    feet = tri + np.clip(t, 0., 1.)[:, :, None]*edges
    closest = np.sum((feet-seed)**2, axis=2).argmin(1)
    q[~inside] = feet[~inside, closest[~inside]]
    distance = np.sum((q-seed)**2, axis=1)
    k = distance.argmin()
    if distance[k] <= reach**2:
        return q[k], near[k]


def _overlap(mask, origin, z0, layer, pt, n, radius, depth):
    """Estimate pixels common to the model and two sections of a normal exit."""
    x, y = np.floor((pt[:2]-origin)/PITCH).astype(int)
    pad = math.ceil((radius+layer)/PITCH)
    left, bottom = max(0, x-pad), max(0, y-pad)
    iy, ix = np.nonzero(mask[bottom:y+pad+1, left:x+pad+1])
    xy = origin + (np.column_stack((ix+left, iy+bottom))+.5)*PITCH - pt[:2]
    radial = np.sum(xy**2, axis=1)
    axial = xy @ n[:2]
    inside = np.ones(len(ix), bool)
    for dz in (z0-pt[2], z0-layer-pt[2]):
        along = axial + dz*n[2]
        inside &= (along >= -depth) & (radial+dz**2-along**2 <= radius**2+1e-14)
    return int(inside.sum())


def guided_birth_sites(engine, surfaces, stack, bed, pin, layer, face_at, eligible, depth):
    """Rank real mesh points from the original component's first print plane."""
    if pin.comp_key is None or pin.birth_z is None or pin.birth_origin is None:
        return []
    face = face_at(pin.point, pin.normal)
    if face is None or surfaces is None or surfaces.shell_id is None:
        return []
    shell = surfaces.shell_id[face]
    birth = np.asarray(pin.birth_origin)
    z0 = print_plane(pin.birth_z, bed.bed_z, layer)
    origin = birth[:2] - PITCH*SIZE/2
    mask = engine.rasterize_slice(z0, origin, PITCH, SIZE, SIZE)
    li, label = pin.comp_key
    coarse = stack["layer_labels"][li]
    # Intersect with the exact original label, even when bulk dz differs from layer.
    xy = origin + (np.arange(SIZE)[:, None]+.5)*PITCH
    x, y = np.floor((xy-stack["origin_xy"])/stack["pixel_mm"]).astype(int).T
    h, w = coarse.shape
    mask &= (x >= 0) & (x < w)
    mask &= ((y >= 0) & (y < h))[:, None]
    mask &= coarse[np.ix_(y.clip(0, h-1), x.clip(0, w-1))] == label
    if not mask.any():
        return []

    delta = np.array([.48, .48, layer])
    ids = np.unique(engine._segment_candidates(birth-delta, birth+delta))
    ids = ids[(surfaces.shell_id[ids] == shell) & (engine.tri_normals[ids, 2] < -.15)
              & (surfaces.labels[ids] != "PROTECTED")]
    options = []
    down = np.array([0., 0., -1.])
    radius = min(.09, pin.tip_diam/2)
    for i, j, margin in _pixels(mask, radius):
        seed = np.array([*(origin + (np.array([i, j])+.5)*PITCH), z0])
        hit = engine.ray_hit_face(seed, down, t_min=0., max_dist=2*layer)
        sites = [(seed + hit[0]*down, hit[1])] if hit else []
        local = _nearest(engine, ids, seed, layer)
        if local is not None:
            sites.append(local)
        for pt, idx in sites:
            n = engine.tri_normals[idx]
            if (n[2] >= -.15 or pt[2] >= z0-1e-8 or surfaces.shell_id[idx] != shell
                    or surfaces.labels[idx] == "PROTECTED" or (abs(pt-birth) > delta).any()
                    or any(math.dist(pt, q) < .003 and n@m > .99 for _, q, m in options)
                    or face_at(pt, n) != idx or not eligible(pt, n)):
                continue
            count = _overlap(mask, origin, z0, layer, pt, n, radius, depth)
            options.append(((-count, -margin, math.dist(pt, birth)), pt, n))
    result = []
    thin = 0
    for (_, neg_margin, _), pt, n in sorted(options, key=lambda item: item[0]):
        # Allow up to two extra edge or narrow-ridge sites when the ten best
        # scores all come from the thicker interior.
        edge = -neg_margin <= .04
        if len(result) >= 10 and not edge:
            continue
        if all(math.dist(pt, q) >= .04 for q, _ in result):
            result.append((pt, n))
            thin += int(edge)
            if len(result) >= 10 and thin >= 2:
                break
    return result
