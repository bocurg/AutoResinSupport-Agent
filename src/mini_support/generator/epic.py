"""Pose-independent recognition of a bevelled miniature pedestal."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .mesh_ops import TriangleSoupEngine
from .orientation_advisor import (OrientationCandidate, _exact_evaluate_orientation,
                                  _parse_axis_vec)


@dataclass(frozen=True)
class EpicBase:
    normal: tuple
    area: float
    fill: float
    aspect: float
    beyond: float
    score: float


def detect_epic(triangles):
    e = TriangleSoupEngine(triangles)
    span = float(max(e.bbox_max-e.bbox_min))
    scale = min(1., span/7, 18/max(span, 1e-9))
    if scale < .65:
        return None
    _, v = np.unique(np.round(e.tris.reshape(-1,3), 5), axis=0, return_inverse=True)
    v = v.reshape(-1,3)
    edges = np.sort(np.stack((v, np.roll(v,-1,1)), axis=-1).reshape(-1,2))
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = inverse.ravel().argsort()
    start = (np.cumsum(counts)-counts)[counts == 2]
    a, b = order[start]//3, order[start+1]//3
    flat = (e.tri_normals[a]*e.tri_normals[b]).sum(1) > .99996
    graph = coo_matrix((np.ones(flat.sum()), (a[flat], b[flat])), shape=(len(v),len(v)))
    _, group = connected_components(graph, directed=False)
    areas = np.bincount(group, e.tri_areas)
    best = None
    for k in np.flatnonzero(areas >= 4.):
        ids = np.flatnonzero(group == k)
        n = np.average(e.tri_normals[ids], axis=0, weights=e.tri_areas[ids])
        if np.linalg.norm(n) < .9999:
            continue
        n /= np.linalg.norm(n)
        center = np.average(e.tri_centroids[ids], axis=0, weights=e.tri_areas[ids])
        points = e.tris[ids].reshape(-1,3) - center
        beyond = float(((e.tris-center) @ n).max())
        if beyond > .05 or abs(points@n).max() > .005:
            continue
        align, _ = Rotation.align_vectors([[0.,0.,-1.]], [n])
        xy = align.apply(points)[:,:2]
        try:
            hull = ConvexHull(xy)
        except QhullError:
            continue
        if hull.volume < 4 or not .96 <= areas[k]/hull.volume <= 1.01:
            continue
        boundary = xy[hull.vertices]
        axes = np.roll(boundary,-1,axis=0) - boundary
        axes /= np.linalg.norm(axes,axis=1)[:,None]
        sizes = np.stack([np.ptp(xy@axis.T,axis=0)
                          for axis in (axes, axes[:,::-1]*[-1,1])])
        dims = sizes[:, sizes.prod(0).argmin()]
        fill, aspect = areas[k]/dims.prod(), dims.min()/dims.max()
        if fill < .85 or aspect < .65:
            continue
        rim = np.r_[a[(group[b]==k)&(group[a]!=k)], b[(group[a]==k)&(group[b]!=k)]]
        normals = e.tri_normals[rim]
        tilt = normals@n
        bevel = (tilt > .12) & (tilt < .96)
        if bevel.sum() < 3:
            continue
        # Require outward widening all around the base, not a one-sided
        # heel bevel, an inward socket rim, or a flat weapon end.
        side = align.apply(normals[bevel])[:,:2]
        angles = np.sort(np.arctan2(side[:,1], side[:,0]))
        if np.diff(np.r_[angles, angles[0]+2*np.pi]).max() > 2.4:
            continue
        xyz = align.apply(e.tris.reshape(-1,3)-center)
        body = xyz[xyz[:,2] > .5*dims.min()]
        if not len(body) or xyz[:,2].max() < dims.max() or np.ptp(body[:,:2],axis=0).min() < .5*dims.min():
            continue
        if np.linalg.norm(body[:,:2].mean(0)) > .8*dims.max():
            continue
        score = float(scale*fill*aspect*math.sqrt(areas[k]))
        if best is None or score > best.score:
            best = EpicBase(tuple(map(float,n)),float(areas[k]),float(fill),float(aspect),beyond,score)
    return best


def epic_orientation(triangles, base, on_plate, front_axis="none", extra=()):
    """Constrain the bed normal first, then minimize footprint and peel cost."""
    align, _ = Rotation.align_vectors([[0.,0.,-1.]], [base.normal])
    pts = align.apply(triangles.reshape(-1,3))
    if on_plate and np.ptp(pts[:,2]) <= 0:
        raise ValueError("Degenerate Epic model")
    def pose(yaw, tilt=0.):
        r = Rotation.from_euler("x", tilt, degrees=True)*Rotation.from_euler("z",yaw,degrees=True)*align
        return OrientationCandidate(*map(float,r.as_euler("xyz", degrees=True)))
    def footprint(yaw):
        q = Rotation.from_euler("z",yaw,degrees=True).apply(pts)
        return np.ptp(q[:,:2],axis=0).prod()
    yaw = min(range(0,90,5), key=footprint)
    if on_plate:
        if base.beyond > 1e-5:
            raise ValueError("Epic base cannot sit flush: protruding geometry")
        return pose(yaw)
    front = _parse_axis_vec(front_axis)
    def cost(c):
        m = _exact_evaluate_orientation(triangles, c, front)
        return (m.peak_area_mm2 + .7*m.max_area_jump_mm2 + 2*m.island_count
                + .15*m.overhang_area_mm2 + m.suction_cup_max_mm2 + 5*m.front_downward_penalty)
    return min([pose(yaw, tilt) for tilt in (0, 7, -7, 14, -14)] + list(extra), key=cost)
