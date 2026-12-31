"""Convex birth seats. All distances are posed model millimetres.

The axis points out of the solid. The cap is centred at P - depth * axis.
This evidence is never used as a single-face normal or a plane exemption.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from .config import V074Config

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from ..formats.chitubox_writer import SupportPath, build_frustum_triangles
from .birth_footprint import (_adjacency, _connected, _downward_chain, _edge_inside,
                              _paint_polygon, excluded_role)
from .mesh_ops import clip_polygon, cone_clear, frustum_intersections, polygon_area
from .surface_classifier import contact_reason, contact_visibility

# A local verification grid, independent of both the bulk stack and the bed phase.
PITCH = .001
EPS = .00005


@dataclass(frozen=True)
class ApexEvidence:
    xyz: tuple
    bisector: tuple
    axis: tuple
    angular_offset_deg: float
    min_normal_dot: float
    solid_length_mm: float
    section_widths_mm: tuple
    diameter: float
    penetration_mm: float
    contact_area_mm2: float
    effective_area_mm2: float
    early_contact_area_mm2: float
    early_contact_width_mm: float
    first_supported_layer: int
    first_layer_z: float
    cap_center_z: float
    contact_faces: int
    birth_branch_verified: bool = True


def bisector(normals):
    """Minimum spherical cap, independent of face order and tessellation.

    Minimize |w|^2 subject to Nw >= 1. Normalizing the minimizer maximizes
    the minimum dot product. Infeasible fans have no open common hemisphere.
    """
    n = np.asarray(normals, float)
    norm = np.linalg.norm(n,axis=1)
    if not len(n) or np.any(norm < 1e-10):
        return None
    n = np.unique(np.round(n/norm[:,None],12),axis=0)
    opt = minimize(lambda w: .5*(w@w), np.zeros(3), jac=lambda w: w,
                   constraints=dict(type="ineq", fun=lambda w: n@w-1., jac=lambda w: n),
                   method="SLSQP", options={"ftol":1e-11, "maxiter":50})
    if not opt.success or min(n@opt.x) < 1.-1e-7:
        return None
    return opt.x/np.linalg.norm(opt.x)


def eligible(c):
    return (c.role == "island" and not excluded_role(c) and c.comp_key is not None
            and c.birth_origin is not None and c.surface == "VISIBLE" and not c.plate_area
            and not c.protection_reason)


def _peg_taper(engine, p, *, smooth=False):
    # A straight post can appear to widen if measured diagonally from a
    # corner. Require independent growth in closed horizontal sections too.
    size, pitch = 240, .008
    origin = p[:2] - size * pitch / 2
    previous = None
    widths = []
    for step, h in enumerate((.04, .08, .12)):
        section = engine.rasterize_slice(p[2] + h, origin, pitch, size, size)
        labels, _ = ndimage.label(section)
        if previous is None:
            y, x = np.nonzero(section)
            if not len(x):
                return False
            dis = np.hypot(x - size / 2 + .5, y - size / 2 + .5)
            if dis.min() * pitch > .08:
                return False
            i = dis.argmin()
            label = labels[y[i], x[i]]
        else:
            ids = np.unique(labels[previous & section])
            if len(ids) != 1:
                return False
            label = ids[0]
        previous = labels == label
        clipped = bool(previous[[0, -1]].any() or previous[:, [0, -1]].any())
        w = float(2 * pitch * ndimage.distance_transform_edt(previous).max())
        if clipped:
            # Merging into a wider solid host by h=0.12 confirms taper once early slices grew cleanly.
            if step == 2 and len(widths) == 2 and widths[0] < (.75 if smooth else .35) and widths[1] >= 1.15 * widths[0]:
                return True
            return False
        widths.append(w)
    if smooth:
        return widths[0] < .75 and widths[1] >= widths[0] * .98 and widths[2] >= 1.15 * widths[0]
    return widths[0] < .35 and widths[2] >= 1.20 * widths[0] and widths[1] >= widths[0]


def _convex_fan(engine, fan, graph, p, rejects=None, *, allow_peg=False):
    def reject(reason):
        if rejects is not None:
            rejects[reason] = rejects.get(reason,0)+1
        return None
    normals = engine.tri_normals[fan]
    # Two genuinely downward flanks, not the upper wall of a sloped foot.
    down = normals[normals[:,2] < -.02]
    peg = len(down)<2 or (down@down.T).min()>.5+1e-8
    if peg:
        # One small cut face bounded by steep walls may be a truncated tip.
        # This only admits an axis search, never credits an anchor.
        area = engine.tri_areas[np.asarray(fan)[normals[:,2]<-.02]].sum()
        cut = (len(down)>0 and area<=.06 and (normals[:,2]>=-.02).any()
               and np.min(normals@normals.T)<=.50)
        # A tessellated rounded extremity can have virtually parallel
        # incident facets. Require a full lower fan and growth away from
        # the actual minimum. The manifold, convexity and seat proofs below
        # are identical for both kinds of tip.
        smooth = len(fan)>=3 and len(down)==len(fan) and (normals@normals.T).min()>.50
        if (not allow_peg or not (cut or smooth) or not _peg_taper(engine, p, smooth=smooth)):
            return reject("insufficient_downward_flanks")
    rel = engine.tris[fan]-p
    if rel[:,:,2].min() < -EPS or (rel@normals.T).max() > EPS:
        return reject("nonconvex_minimum")
    # Each incident edge must have exactly two oppositely wound faces.
    # Check dihedral orientation locally, including nearly coplanar seams.
    allowed = set(fan)
    if _connected(fan[0],graph,allowed) != allowed:
        return reject("disconnected_fan")
    for i in fan:
        count = 0
        for j, edge in graph[i].items():
            if j not in allowed:
                continue
            count += 1
            if ((engine.tris[j]-p)@engine.tri_normals[i]).max() > EPS:
                return reject("concave_dihedral")
            def forward(face):
                tri = engine.tris[face]
                return np.array_equal(tri[(np.argmax((tri == edge[0]).all(1))+1)%3],edge[1])
            if forward(i) == forward(j):
                return reject("inconsistent_winding")
        if count != (1 if len(fan) == 2 else 2):
            return reject("nonmanifold_fan")
    u = bisector(normals)
    if peg and u is not None and u[2] > -.65:
        horizontal = np.linalg.norm(u[:2])
        if horizontal > 1e-10:
            u = np.r_[u[:2]*math.sqrt(1-.68**2)/horizontal,-.68]
    if u is None or u[2] > -.65 or min(normals@u) < .12:
        return reject("unsafe_bisector")
    return u


def _basis(u):
    x = np.cross(u,np.eye(3)[np.argmin(abs(u))])
    x /= np.linalg.norm(x)
    return x, np.cross(u,x)


def _section_widths(engine, surfaces, shell, p, axis, *, tapered_post=False):
    # Opposed first exits, never distances to another solid beyond a gap.
    x,y = _basis(axis)
    angles = np.arange(12)*math.pi/12
    directions = np.outer(np.cos(angles),x)+np.outer(np.sin(angles),y)
    widths = []
    for h in (.04,.08,.12):
        center = p-h*axis
        chords = []
        for d in directions:
            chord = 0.
            for v in (d,-d):
                hit = engine.ray_hit_face(center,v,t_min=1e-7,max_dist=1.)
                if hit is None:
                    chord += 1.  # truncated lower bound, e.g. along a ridge
                    continue
                distance,i = hit
                if surfaces.shell_id[i] != shell or engine.tri_normals[i]@v <= 0:
                    return None
                chord += distance
            chords.append(chord)
        widths.append(float(min(chords)))
    a,b,c = widths
    if tapered_post:
        if a < .012 or c < .045:
            return None
        if a >= .12:
            if b < a or c < 1.10*a:
                return None
        elif b < 1.2*a or c < 1.2*b:
            return None
        return tuple(widths)
    if a < .012 or b < 1.2*a or c < 1.2*b or c < .045:
        return None
    return tuple(widths)


@dataclass
class ApexSite:
    engine: object
    surfaces: object
    bed: object
    cfg: object
    p: np.ndarray
    fan: list
    graph: dict
    bisector: np.ndarray
    layer: float
    index: int
    plane: float
    mask: np.ndarray
    origin: np.ndarray
    solids: dict = field(default_factory=dict)
    exposed: dict = field(default_factory=dict)

    @classmethod
    def create(cls, engine, surfaces, stack, bed, seed, face, layer, cfg):
        sites = cls.sites(engine, surfaces, stack, bed, seed, face, layer, cfg)
        return sites[0] if sites else None

    @classmethod
    def sites(cls, engine, surfaces, stack, bed, seed, face, layer, cfg, rejects=None):
        def reject(reason):
            if rejects is not None:
                rejects[reason] = rejects.get(reason,0)+1
            return []

        multiple = isinstance(cfg, V074Config)
        if (not cfg.enable_apex_seated_contact or not eligible(seed) or face is None
                or surfaces is None or surfaces.shell_id is None or bed is None):
            return reject("missing_context")
        q = np.asarray(seed.birth_origin)
        li,label = seed.comp_key
        z = float(stack["zs"][li])
        # Follow the original birth below its own slice, never across a later
        # merge. The exact vertex need not land on the coarse raster pixel.
        ids = np.unique(engine._segment_candidates(q-.35,q+.35))
        ids = ids[((engine.tri_min[ids] <= q+.35)&(engine.tri_max[ids] >= q-.35)).all(1)]
        graph = _adjacency(engine,ids)
        shell = surfaces.shell_id[face]
        local = set(ids[(surfaces.shell_id[ids] == shell)&(engine.tri_min[ids,2] <= z+EPS)])
        if face not in local:
            return reject("wrong_birth_shell")
        if not surfaces.closed_faces[face]:
            return reject("open_birth_shell")
        branch = _connected(face,graph,local,lambda edge: min(edge[:,2]) <= z+EPS)
        vertices = np.unique(engine.tris[sorted(branch)].reshape(-1,3),axis=0)
        lowest = float(vertices[:,2].min())
        if lowest > q[2]+EPS or q[2]-lowest > stack["dz_mm"]+EPS:
            return reject("birth_height")
        # A flat-bottomed ridge can seat away from either end of a long edge.
        candidates = [v for v in vertices if v[2] <= lowest+1e-8]
        for i in sorted(branch):
            for j,edge in graph[i].items():
                if j <= i or j not in branch or max(edge[:,2]) > lowest+1e-8:
                    continue
                a,b = edge
                d = b-a
                if d@d > 1e-12:
                    t = (q-a)@d/(d@d)
                    if 0 < t < 1:
                        candidates.append(a+t*d)
                if multiple and d@d > 1e-12:
                    # Project onto the interior even when a ridge terminates at
                    # a vertex whose full fan cannot provide a convex seat.
                    for offset in (.04, -.04, .08, -.08, .12, -.12):
                        f = np.clip(t, 0., 1.) + offset/math.sqrt(d@d)
                        if 0 < f < 1:
                            candidates.append(a+f*d)
        if not candidates:
            return reject("no_minimum")
        ordered = sorted(candidates,key=lambda v: (math.dist(q,v),*v))
        if not multiple:
            ordered = ordered[:1]
        if not _birth_label(engine,branch,stack,li,label):
            return reject("birth_label")
        found = []
        for p in ordered:
            if any(math.dist(p,x.p)<1e-7 for x in found):
                continue
            if math.dist(p,q) > .16:
                reject("migration_limit")
                break
            fan = list(ids[(engine.tris[ids] == p).all(2).any(1)])
            if not fan:
                fan = [i for i in branch if any(math.dist(p,a)+math.dist(p,b) <= math.dist(a,b)+1e-10
                                                for a,b in graph[i].values())]
            if (len(fan)<2 or not set(fan).issubset(branch)
                    or not np.isin(surfaces.labels[fan],("VISIBLE","HIDDEN")).all()):
                reject("fan_topology")
                continue
            u = _convex_fan(engine,fan,graph,p,rejects,allow_peg=multiple)
            if u is None:
                continue
            reason = contact_reason(engine,surfaces,p,u)
            if reason or contact_visibility(engine,p,u) == "PROTECTED":
                reject(reason or "inaccessible_surface")
                continue
            index = math.floor((lowest-bed.bed_z)/layer-.5+1e-8)+1
            plane = bed.bed_z+(index+.5)*layer
            size = 240
            origin = p[:2]-size*PITCH/2
            mask = engine.rasterize_slice(plane,origin,PITCH,size,size)
            mask = ndimage.binary_erosion(mask,structure=np.ones((1,3),bool))
            if not mask.any():
                reject("empty_first_plane")
                continue
            found.append(cls(engine,surfaces,bed,cfg,p,fan,graph,u,layer,index,plane,mask,origin))
        return found

    def axes(self):
        u = self.bisector
        yield u
        # Fan about the projected vertical and the orthogonal tangent. Both
        # signs are tested independently, with the seat re-centred each time.
        tangent = np.array([0.,0.,1.])-u*u[2]
        if np.linalg.norm(tangent) < 1e-6:
            tangent = _basis(u)[0]
        tangent /= np.linalg.norm(tangent)
        angle = math.radians(min(6.,abs(self.cfg.apex_fan_angle_deg)))
        if angle:
            for d in (tangent,np.cross(u,tangent)):
                for sign in (1,-1):
                    yield math.cos(angle)*u+sign*math.sin(angle)*d

    def solid(self, axis):
        # The final audit reproduces the exact resolved tip, including
        # machine-precision changes of direction between different depths.
        key = tuple(axis)
        if key not in self.solids:
            self.solids[key] = self._measure(axis)
        return self.solids[key]

    def _measure(self, axis):
        e = self.engine
        if (axis[2] > -.65 or min(e.tri_normals[self.fan]@axis) < .12
                or axis@self.bisector < math.cos(math.radians(6))-1e-9):
            return None
        hit = e.ray_hit_face(self.p,-axis,t_min=1e-6,max_dist=math.dist(e.bbox_min,e.bbox_max)+1.)
        if not hit:
            return None
        length, i = hit
        shell = self.surfaces.shell_id[self.fan[0]]
        # Count only up to the first interface. With overlapping closed
        # shells this can be an entry into the next solid, not the exit of
        # this one. Never borrow any of the second shell's chord.
        tapered = isinstance(self.cfg, V074Config)
        min_len = .16 if tapered else .20
        if (length < min_len
                or e.ray_first_hit(self.p,axis,t_min=1e-6,max_dist=.14) is not None):
            return None
        widths = _section_widths(e,self.surfaces,shell,self.p,axis,tapered_post=tapered)
        return (float(length),widths) if widths else None


def _birth_label(engine, branch, stack, li, label):
    z = stack["zs"][li]
    a,b = engine._slice_segments(z,np.array(sorted(branch)))
    grid = stack["layer_labels"][li]
    for x,y in zip(a,b):
        points = np.linspace(x[:2],y[:2],2+int(math.dist(x,y)*4/stack["pixel_mm"]))
        ix,iy = np.floor((points-stack["origin_xy"])/stack["pixel_mm"]).astype(int).T
        ok = (ix>=0)&(iy>=0)&(ix<grid.shape[1])&(iy<grid.shape[0])
        if np.any(grid[iy[ok],ix[ok]] == label):
            return True
    return False


def _seat_polygons(site, axis, sp, path, polygons, normals, limits):
    e, m = site.engine, site.surfaces
    p = site.p
    if not set(site.fan).issubset(polygons):
        return False
    # The footprint must stay connected *after* clipping. The short sides
    # of a finely tessellated ridge may span many non-incident triangles.
    connected = _connected(site.fan[0],site.graph,polygons,
                           lambda edge: _edge_inside(edge,normals,limits))
    if connected != set(polygons):
        return False
    shell = m.shell_id[site.fan[0]]
    for i,poly in polygons.items():
        n = e.tri_normals[i]
        if (m.shell_id[i] != shell or m.labels[i] not in ("VISIBLE","HIDDEN")
                or n@axis < .12 or ((poly-p)@axis).max() > EPS
                or ((p-poly[0])@n) > .001):
            return False
        if any((poly.min(0) <= box[3:]).all() and (poly.max(0) >= box[:3]).all()
               for box in site.cfg.protected_regions):
            return False
        # A centroid label is insufficient on partially buried triangles.
        center = poly.mean(0)
        key = (i,*center)
        if key not in site.exposed:
            site.exposed[key] = (not contact_reason(e,m,center,n)
                                 and contact_visibility(e,center,n) != "PROTECTED")
        if not site.exposed[key]:
            return False
    # Reserve both the penetration band and actual outward taper. Only the
    # continuous incident skin can be exempt, never an entire model shell.
    a = np.asarray(sp.contact_xyz)
    length = math.dist(a,path.tip_end)
    r = sp.tip_radius
    # The 2 um reserve can extend onto the next facets of a fine ridge.
    # Allow smooth adjacent faces only in this extra band, not in the tip.
    reserve = set(polygons)
    for _ in range(2):
        reserve |= {j for i in reserve for j in site.graph[i]
                    if m.shell_id[j] == shell and m.labels[j] in ("VISIBLE","HIDDEN")
                    and e.tri_normals[i]@e.tri_normals[j] > .98
                    and e.tri_normals[j]@axis >= .12}
    return (length > .35 and e.envelope_clear(a, a+.35*axis,
            r,r+(path.neck-r)*.35/length,exempt=list(polygons))
            and e.envelope_clear(a-.002*axis,a,r,r,exempt=list(reserve))
            and cone_clear(e,a,path.tip_end,r,path.neck,
                           max(.14,site.cfg.tip_safe_clearance_mm),(p,axis)))


def _first_overlap(site, sp, path, polygons, normals, limits):
    # Project only the part of the connected seat below the *first* actual
    # print plane. No nominal disk area, later model layer or nearby label.
    plane = site.plane
    mask = np.zeros_like(site.mask)
    for i,poly in polygons.items():
        if site.engine.tri_normals[i,2] >= 0:
            continue
        cut = clip_polygon(poly,np.array([0.,0.,1.]),plane)
        if len(cut) >= 3:
            _paint_polygon(mask,cut[:,:2],site.origin,PITCH)
    y,x = np.nonzero(mask & site.mask)
    if not len(x):
        return None
    xy = site.origin+(np.column_stack((x,y))+.5)*PITCH
    # Require a common XY patch inside the real 16-gon on both adjacent
    # planes. This includes the case where the first plane cuts only a rim
    # above the cap centre. From the lower plane on, the ordinary inscribed
    # per-layer witnesses must make it all the way to the pillar and bed.
    lower = plane-site.layer
    if not _downward_chain(sp,path,lower,site.layer,site.bed):
        return None
    bounds = limits-np.maximum(plane*normals[:,2],lower*normals[:,2])
    inside = (xy@normals[:,:2].T <= bounds).all(1)
    mask.fill(False)
    mask[y[inside],x[inside]] = True
    labels,count = ndimage.label(mask)
    if not count:
        return None
    # Never sum disconnected pixels or use a satellite to inflate width.
    if count > 1:
        mask = labels == (1+np.argmax(np.bincount(labels.ravel())[1:]))
    area = float(mask.sum()*PITCH**2)
    width = float(2*PITCH*(ndimage.distance_transform_edt(mask).max()-.5))
    if area < site.cfg.apex_min_overlap_mm2 or width < site.cfg.apex_min_width_mm:
        return None
    return area,width


def safe_apex_cap(site, sp, rejects=None):
    """Prove one resolved writer geometry. Caller must still route the arm."""
    def reject(reason):
        if rejects is not None:
            rejects[reason] += 1
        return None

    path = SupportPath.resolve(sp)
    a = np.asarray(sp.contact_xyz)
    axis = (np.asarray(path.tip_end)-a)/path.length
    depth = sp.penetration_mm
    if (not site.cfg.enable_apex_seated_contact or sp.tip_radius not in (.07,.08)
            or depth is None or not 0 < depth <= .026
            or (site.cfg.visible_depth_override is not None and depth > site.cfg.visible_depth_override)
            or math.dist(site.p-depth*axis,a) > 1e-7):
        return reject("apex_depth")
    solid = site.solid(axis)
    min_len = .16 if isinstance(site.cfg, V074Config) else .20
    if not solid or solid[0] < max(min_len, 8*depth) or depth > .08*solid[0]:
        return reject("apex_solid")
    radius = sp.tip_radius
    mesh = np.frombuffer(build_frustum_triangles(a,path.tip_end,radius,path.neck),
                         dtype="<f4").reshape(-1,3,3).astype(float)
    polygons,normals,limits = frustum_intersections(site.engine,mesh)
    if not _seat_polygons(site,axis,sp,path,polygons,normals,limits):
        return reject("apex_skin")
    areas = {i:polygon_area(poly) for i,poly in polygons.items()}
    total = math.fsum(areas.values())
    if total < site.cfg.apex_min_contact_mm2:
        return reject("apex_area")
    early = _first_overlap(site,sp,path,polygons,normals,limits)
    if early is None:
        return reject("apex_first_layer")
    # Credit only the smaller of axial projected seat and the XY connection.
    projected = math.fsum(area*(site.engine.tri_normals[i]@axis) for i,area in areas.items())
    return ApexEvidence(tuple(site.p),tuple(site.bisector),tuple(axis),
                        math.degrees(math.acos(np.clip(axis@site.bisector,-1.,1.))),
                        float(min(site.engine.tri_normals[site.fan]@axis)),solid[0],solid[1],
                        2*radius,depth,total,min(projected,early[0]),*early,
                        site.index,site.plane,float(a[2]),len(polygons))
