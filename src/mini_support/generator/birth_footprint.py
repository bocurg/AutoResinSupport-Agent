"""DEC-002. Local geometric witnesses for an inboard birth contact."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage

from ..formats.chitubox_writer import FRUSTUM_SIDES, SupportPath, build_frustum_triangles
from .mesh_ops import (clip_polygon, frustum_intersections, max_cap_penetration_mm,
                       polygon_area)


MAX_WALK = .20
MIN_DOT = math.cos(math.radians(15.))
# Local verification grid, independent of the coarse component pitch.
PITCH = .002
MIN_WIDTH = 3*PITCH


@dataclass(frozen=True)
class FootprintEvidence:
    geometric_birth_z: float
    contact_min_z: float
    contact_area_mm2: float
    early_contact_area_mm2: float
    early_contact_width_mm: float
    first_supported_layer: int  # zero-based, measured from the physical bed
    birth_branch_verified: bool
    first_layer_z: float
    early_surface_area_mm2: float
    backface_margin_mm: float
    migration_mm: float

    def rank(self, diameter):
        return (self.early_contact_area_mm2, self.early_contact_width_mm,
                self.backface_margin_mm, self.contact_area_mm2, diameter, -self.migration_mm)


def excluded_role(c):
    return next((name for name in ("wrist","terminal_birth","critical_birth","load_critical")
                 if getattr(c,name)), None)


def eligible(c):
    return (c.role == "island" and c.surface == "VISIBLE" and c.comp_key is not None
            and not excluded_role(c)
            and -.95 <= c.normal[2] <= -.35 and not c.plate_area and c.birth_origin is not None
            and np.linalg.norm(np.subtract(c.point,c.birth_origin)) < 1e-6)


def _connected(start, neighbors, allowed, edge_ok=None):
    seen = {start}
    pending = [start]
    while pending:
        for other, edge in neighbors.get(pending.pop(), {}).items():
            if other in allowed and other not in seen and (edge_ok is None or edge_ok(edge)):
                seen.add(other)
                pending.append(other)
    return seen


def _adjacency(engine, ids):
    # Use actual shared edges. A nearby tooth, a coincident vertex and a
    # non-manifold seam are not traversable.
    edges = defaultdict(list)
    graph = defaultdict(dict)
    for i in ids:
        tri = [tuple(p) for p in engine.tris[i]]
        for j, vertex in enumerate(tri):
            edges[tuple(sorted((vertex,tri[j-1])))].append(int(i))
    for edge, incident in edges.items():
        if len(incident) == 2:
            i,j = incident
            graph[i][j] = graph[j][i] = np.asarray(edge)
    return graph


def _edge_inside(edge, normals, limits):
    """Clipped neighbours must still share a segment of positive length."""
    left, right = edge @ normals.T - limits
    if np.any((left > 0) & (right > 0)):
        return False
    entering, leaving = left > 0, right > 0
    lo = (left[entering]/(left-right)[entering]).max(initial=0.)
    hi = (left[leaving]/(left-right)[leaving]).min(initial=1.)
    return (hi-lo)*np.linalg.norm(edge[1]-edge[0]) > 1e-8


def _tangent_walk(triangles, normal, start, end):
    """Cover the entire projected migration segment, including narrow slots.

    Barycentric coordinates along the segment are affine. Intersect their
    nonnegative intervals on each triangle and check for gaps in the union.
    """
    a, b, c = triangles.transpose(1,0,2)
    u, v = b-a, c-a
    den = np.cross(u,v) @ normal
    def weights(p):
        x = (np.cross(p-a,v) @ normal)/den
        y = (np.cross(u,p-a) @ normal)/den
        return np.column_stack((x,y,1-x-y))
    w = weights(start)
    delta = weights(end)-w
    t = np.divide(-w,delta,out=np.zeros_like(w),where=delta != 0)
    lo = np.where(delta > 0,t,0.).max(1)
    hi = np.where(delta < 0,t,1.).min(1)
    hi[((delta == 0)&(w < -1e-9)).any(1)] = -1.
    reach = 0.
    for i in np.argsort(lo):
        if lo[i] > reach+1e-8:
            break
        reach = max(reach,hi[i])
        if reach >= 1.-1e-8:
            return True
    return False


def _downward_chain(sp, path, plane, layer, bed):
    """Witness overlapping horizontal sections down to the vertical pillar.

    For each successive plane, project the previous axis centre vertically.
    Its projection and the new centre must lie in one convex member, or in
    the knee. Use inscribed radii so a polygon corner cannot supply overlap.
    """
    a, k = np.asarray(sp.contact_xyz), np.asarray(sp.knee_xyz)
    if (sp.base_z is None or abs(sp.base_z-bed.base_z) > 1e-6 or k[2] < bed.knee_min_z
            or bed.raft_bottom > bed.bed_z+layer/2 or bed.raft_top < bed.base_z
            or not a[2] >= plane > k[2] or min(sp.base_bot_radius,sp.pillar_radius) <= 0):
        return False
    joint = k if sp.standoff_xyz is None else np.asarray(sp.standoff_xyz)
    if a[2] <= joint[2] or (sp.standoff_xyz is not None and joint[2] <= k[2]):
        return False
    z = plane-np.arange(math.ceil((plane-k[2])/layer)+1)*layer
    def axis_at(top, bottom):
        t = ((top[2]-z)/(top[2]-bottom[2]))[:,None]
        return top+(bottom-top)*t
    centers = axis_at(a,joint)
    if sp.standoff_xyz is not None:
        centers[z < joint[2]] = axis_at(joint,k)[z < joint[2]]
    centers[-1,:2] = k[:2]
    lower = centers[1:]
    projected = centers[:-1].copy()
    projected[:,2] = z[1:]
    # The remaining horizontal planes have the same pillar/foot/pad axis.
    def inside(x, start, end, radius):
        axis = np.subtract(end,start)
        t = ((x-start) @ axis)/(axis @ axis)
        d = np.linalg.norm(x-start-t[:,None]*axis,axis=1)
        return ((t >= -1e-8) & (t <= 1+1e-8)
                & (d < radius*math.cos(math.pi/FRUSTUM_SIDES)-PITCH))
    pieces = [(a,path.tip_end,sp.tip_radius)]
    if path.arm_start is not None:
        pieces.append((np.asarray(path.arm_start),k,path.neck))
    linked = np.maximum(np.linalg.norm(lower-k,axis=1),np.linalg.norm(projected-k,axis=1)) < .9*sp.pillar_radius
    for piece in pieces:
        linked |= inside(lower,*piece) & inside(projected,*piece)
    return bool(linked.all())


def _paint_polygon(mask, xy, origin, pitch=PITCH):
    # Rasterize only the projected surface area that actually lies within
    # the frustum and at/below the first model slice.
    v = (xy-origin)/pitch-.5
    x0,y0 = np.maximum(0,np.ceil(v.min(0)).astype(int))
    x1,y1 = np.minimum(np.array(mask.shape[::-1])-1,np.floor(v.max(0)).astype(int))
    if x0 > x1 or y0 > y1:
        return
    y,x = np.ogrid[y0:y1+1,x0:x1+1]
    view = mask[y0:y1+1,x0:x1+1]
    inside = np.ones_like(view)
    for a,b in zip(v,np.roll(v,-1,axis=0)):
        # Down-facing triangles project clockwise.
        inside &= (b[0]-a[0])*(y-a[1]) <= (b[1]-a[1])*(x-a[0])+1e-9
    view |= inside


class BirthPatch:
    """A bounded, smooth, unmerged surface patch attached to one birth."""

    @classmethod
    def create(cls, engine, surfaces, stack, bed, seed, face, layer, protected_regions=()):
        if (face is None or surfaces is None or surfaces.shell_id is None or not eligible(seed)):
            return None
        p, n = np.asarray(seed.birth_origin), engine.tri_normals[face]
        ids = np.unique(engine._segment_candidates(p-.32,p+.32))
        ids = ids[((engine.tri_min[ids] <= p+.32) & (engine.tri_max[ids] >= p-.32)).all(1)]
        graph = _adjacency(engine, ids)
        allowed = set(ids[(surfaces.shell_id[ids] == surfaces.shell_id[face])
                          & (engine.tri_normals[ids]@n >= MIN_DOT)
                          & np.isin(surfaces.labels[ids], ("VISIBLE","HIDDEN"))])
        if face not in allowed:
            return None
        faces = _connected(face,graph,allowed)
        # A sufficient area is necessary, never sufficient proof of a disk.
        if engine.tri_areas[list(faces)].sum() < .8*math.pi*.07**2:
            return None
        birth_z = float(engine.tri_min[list(faces),2].min())
        li, label = seed.comp_key
        if (birth_z > p[2]+1e-6 or p[2]-birth_z > stack["dz_mm"]+1e-6
                or birth_z < stack["zs"][li]-stack["dz_mm"]-1e-6):
            return None
        # Use actual layer centres, phase locked to the bed. A zero-area
        # tangent at a centre is not an exposed layer.
        index = math.floor((birth_z-bed.bed_z)/layer-.5+1e-8)+1
        plane = bed.bed_z+(index+.5)*layer
        # Reject separate minima joining above the first slice. Only the
        # component present at birth can be used, even on the same shell.
        early = {i for i in faces if engine.tri_min[i,2] < plane}
        lowest = min(faces,key=lambda i: engine.tri_min[i,2])
        if _connected(lowest,graph,early,lambda edge: edge[:,2].min() < plane) != early:
            return None
        size = 240
        origin = p[:2]-size*PITCH/2
        mask = engine.rasterize_slice(plane,origin,PITCH,size,size)
        # Coarse X spans round outwards. Remove one verification pixel on
        # either side and require overlap with the exact birth label.
        mask = ndimage.binary_erosion(mask,structure=np.ones((1,3),bool))
        if not mask.any():
            return None
        y,x = np.nonzero(mask)
        ix,iy = np.floor((origin+(np.column_stack((x,y))+.5)*PITCH-
                          stack["origin_xy"])/stack["pixel_mm"]).astype(int).T
        valid = (ix>=0)&(iy>=0)&(ix<stack["nx"])&(iy<stack["ny"])
        hit = np.zeros_like(mask)
        hit[y[valid],x[valid]] = stack["layer_labels"][li][iy[valid],ix[valid]] == label
        if not hit.any():
            return None
        return cls(engine, surfaces, bed, p, n, graph, faces, birth_z, layer, index,
                   plane, origin, mask, hit, protected_regions)

    def __init__(self, engine, surfaces, bed, p, n, graph, faces, birth_z,
                 layer, index, plane, origin, mask, hit, protected_regions):
        self.engine, self.surfaces, self.bed = engine, surfaces, bed
        self.p, self.n, self.graph, self.faces = p, n, graph, faces
        self.birth_z, self.layer, self.index, self.plane = birth_z, layer, index, plane
        self.origin, self.mask, self.hit = origin, mask, hit
        self.protected_regions = protected_regions
        self.triangles = engine.tris[sorted(faces)]

    def candidates(self):
        up = np.array([0.,0.,1.])-self.n[2]*self.n
        up /= np.linalg.norm(up)
        across = np.cross(self.n,up)
        # Bounded fan of true projections, never a vertical shift in space.
        for s in np.arange(.05,.166,.005):
            for lateral in (0.,-.01,.01,-.02,.02):
                q = self.p+s*up+lateral*across
                ray = self.engine.ray_hit_face(q+.05*self.n,-self.n,t_min=.0001,max_dist=.10)
                if not ray or ray[1] not in self.faces:
                    continue
                d,face = ray
                pt = q+(.05-d)*self.n
                n = self.engine.tri_normals[face]
                if pt[2] <= self.plane or n[2] >= -.25:
                    continue
                # Bound arc length on a graph over the local tangent plane.
                walk = math.hypot(s,lateral)/MIN_DOT
                if walk <= MAX_WALK and _tangent_walk(self.triangles,self.n,self.p,pt):
                    yield pt,n,face,walk

    def possible(self, pt, n, radius):
        return pt[2]-radius*math.sqrt(max(0.,1-n[2]**2)) <= self.plane+PITCH

    def prove(self, pt, n, face, walk, sp, branch_ok):
        if (not branch_ok or face not in self.faces or walk > MAX_WALK
                or np.linalg.norm(pt-self.p) > walk+1e-6
                or not _tangent_walk(self.triangles,self.n,self.p,pt)
                or not self.possible(pt,n,sp.tip_radius)):
            return None
        path = SupportPath.resolve(sp)
        axis = np.subtract(path.tip_end,sp.contact_xyz)
        depth, r = sp.penetration_mm, sp.tip_radius
        if (np.linalg.norm(pt-depth*n-sp.contact_xyz) > 1e-6
                or not self.engine.safe_micro_cap(pt,n,r,depth,axis,face,self.surfaces)
                or not _downward_chain(sp,path,self.plane,self.layer,self.bed)):
            return None
        mesh = np.frombuffer(build_frustum_triangles(sp.contact_xyz,path.tip_end,r,path.neck),
                             dtype="<f4").reshape(-1,3,3).astype(float)
        polygons, normals, limits = frustum_intersections(self.engine,mesh)
        if (face not in polygons or not self.faces.issuperset(polygons)
                or _connected(face,self.graph,polygons,
                              lambda edge: _edge_inside(edge,normals,limits)) != set(polygons)
                or (self.engine.tri_normals[list(polygons)]@n).min() < MIN_DOT):
            return None
        total = sum(map(polygon_area,polygons.values()))
        low = min(poly[:,2].min() for poly in polygons.values())
        if total < .8*math.pi*r*r or low >= self.plane:
            return None
        footprint = np.zeros_like(self.mask)
        early = 0.
        for poly in polygons.values():
            # Conservatively reserve even sub-triangle ROIs missed at the
            # face centroid or the centre of the proposed disk.
            if any((poly.min(0) <= box[3:]).all() and (poly.max(0) >= box[:3]).all()
                   for box in self.protected_regions):
                return None
            cut = clip_polygon(poly,np.array([0.,0.,1.]),self.plane)
            if len(cut) >= 3:
                early += polygon_area(cut)
                _paint_polygon(footprint,cut[:,:2],self.origin)
        # Screen out overhanging disk portions and points already past the
        # cap plane. Test the actual XY section, not the projected disk.
        y,x = np.nonzero(footprint & self.mask)
        xy = self.origin+(np.column_stack((x,y))+.5)*PITCH
        valid = ((xy@normals[:,:2].T + self.plane*normals[:,2]) <= limits).all(1)
        footprint.fill(False)
        footprint[y[valid],x[valid]] = True
        labels,count = ndimage.label(footprint)
        if count != 1 or not (footprint & self.hit).any():
            return None
        width = 2*PITCH*(ndimage.distance_transform_edt(footprint).max()-.5)
        area = float(footprint.sum()*PITCH**2)
        if width < MIN_WIDTH or area < max(25*PITCH**2, .005*math.pi*r*r):
            return None
        margin = (self.engine.micro_thickness(pt,n) or .12)-max_cap_penetration_mm(r,depth,axis,n)
        if margin < .002:
            return None
        return FootprintEvidence(self.birth_z,float(low),total,area,float(width),
                                 self.index,True,self.plane,early,float(margin),float(walk))
