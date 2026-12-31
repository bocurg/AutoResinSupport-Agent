"""Printed-plane witnesses for v074 pins and the two seats of an explicit bridge."""
import math
from .config import V074Config, V075Config
import numpy as np
from scipy import ndimage

from ..formats.chitubox_writer import SupportPath, build_frustum_triangles
from .birth_footprint import _adjacency, _connected, _downward_chain, _edge_inside, _paint_polygon
from .mesh_ops import clip_polygon, frustum_intersections, polygon_area, max_cap_penetration_mm


def _local_solid(engine,surfaces,face,point,n,depth,polys,normals,bounds):
    """An open mesh is usable only where the clipped patch itself is sealed.

    No boundary or miswound edge may enter the writer solid. Require a real
    exit through the same shell behind the deepest part of the cap as well.
    """
    hit = engine.ray_hit_face(point,-n,t_min=1.e-6,
                             max_dist=math.dist(engine.bbox_min,engine.bbox_max))
    if (not hit or hit[0]<=depth+.002 or engine.tri_normals[hit[1]]@n>=0
            or surfaces.shell_id[hit[1]]!=surfaces.shell_id[face]):
        return False
    edges = {}
    for i in polys:
        tri = engine.tris[i]
        for j in range(3):
            x,y = tuple(tri[j-1]),tuple(tri[j])
            edges.setdefault(tuple(sorted((x,y))),[]).append(x<y)
    for pair,directions in edges.items():
        if (len(directions)!=2 or directions[0]==directions[1]) and _edge_inside(
                np.asarray(pair),normals,bounds-1e-7):
            return False
    return True


def strong_min_nz(cfg, radius, relay_anchor):
    # Only a 0.22 mm independent relay may use the oblique Epic grade.
    if (relay_anchor and isinstance(cfg,V075Config) and cfg.epic
            and math.isclose(radius,.11,abs_tol=1e-8)):
        return .58
    return .70


def seat_area(engine, surfaces, bed, layer, cfg, point, n, face, cone, *, birth_z=None,
              opposite=False, spec=None, strong=False, verify_contact=None, measured=None, relay_anchor=False):
    """Measure only one connected patch shared by the first model plane and previous pin plane.

    For the lower end of a bridge reflect the Z test. A one-piece bridge has
    two independent contact patches separated by its certified clear middle.
    """
    a, b, r, neck = cone
    a, b = np.asarray(a), np.asarray(b)
    toward = 1 if n[2] < 0 else -1
    depth = float((point-a)@n)
    cap = max_cap_penetration_mm(r,depth,b-a,n)
    if face is None or depth<=0 or cap>cfg.visible_max_cap_depth_mm-2e-6:
        return 0.
    open_patch = not surfaces.closed_faces[face]
    if open_patch:
        if not isinstance(cfg, V074Config) or verify_contact is None:
            return 0.
        label,_,reason = verify_contact(point,n)
        if label=="PROTECTED" or reason:
            return 0.
    if strong:
        hit = engine.ray_hit_face(point, -n, t_min=1e-6, max_dist=6*r)
        if (abs(n[2]) < strong_min_nz(cfg,r,relay_anchor) or (hit and hit[0] < 6*r)
                or (engine.effective_thickness(point,n) or 0.) < 6*r
                or engine.thin_edge_class(point,n) != "relief"):
            return 0.
    mesh = np.frombuffer(build_frustum_triangles(a,b,r,neck), "<f4").reshape(-1,3,3).astype(float)
    polys, normals, bounds = frustum_intersections(engine,mesh)
    if opposite:
        polys = {i:p for i,p in polys.items() if ((p-(a+b)/2)@(b-a)).max() < 0}
    if face not in polys:
        return 0.
    graph = _adjacency(engine,polys)
    if _connected(face,graph,polys,lambda edge: _edge_inside(edge,normals,bounds)) != set(polys):
        return 0.
    sealed = not open_patch or _local_solid(engine,surfaces,face,point,n,cap,polys,normals,bounds)
    # A last-resort birth can have a real clipped contact on an unsealed STL.
    # Never issue a seat certificate for it. Still test the complete patch,
    # printed chain, protected faces and opposing skin before reporting it.
    shallow = (isinstance(cfg,V075Config) and cfg.epic and measured is not None
               and spec is not None and birth_z is not None and not strong
               and r <= .080001 and depth <= .008001 and not opposite)
    if not sealed:
        if not shallow:
            return 0.
        measured["open_patch"] = True
        hit = engine.ray_hit_face(point,-n,t_min=1e-6,max_dist=cap+.002)
        if hit and engine.tri_normals[hit[1]]@n < 0:
            return 0.
    z = point[2] if birth_z is None else (
        max(point[2], birth_z) if (toward == 1 and cfg.epic and isinstance(cfg, V074Config))
        else birth_z
    )
    # Nearest layer centre strictly inside the surface, in build or reverse build order.
    index = (z-bed.bed_z)/layer-.5
    plane = bed.bed_z+(toward*(math.floor(toward*index+1e-8)+1)+.5)*layer
    previous = plane-toward*layer
    if spec is not None and not _downward_chain(spec,SupportPath.resolve(spec),previous,layer,bed):
        return 0.
    pitch, size = .003, 128
    origin = point[:2]-pitch*size/2
    mask = np.zeros((size,size), bool)
    vertical = np.array([0.,0.,float(toward)])
    projected = surface_area = 0.
    curved = cfg.epic and isinstance(cfg, V074Config)
    if surfaces.labels[face] == "PROTECTED":
        return 0.
    reasons = surfaces.protection_reason
    for i,p in polys.items():
        normal = engine.tri_normals[i]
        if any((p.min(0)<=box[3:]).all() and (p.max(0)>=box[:3]).all()
               for box in cfg.protected_regions):
            return 0.
        if surfaces.shell_id[i] != surfaces.shell_id[face]:
            return 0.
        is_prot = surfaces.labels[i] == "PROTECTED"
        hard_prot = is_prot and (reasons is None or reasons[i] in ("", "USER_ROI", "INTERNAL", "ENCLOSED"))
        if hard_prot or (is_prot and not curved):
            return 0.
        dot_n = float(normal @ n)
        if dot_n < (-.25 if curved else .94 if strong else .65):
            return 0.
        area = polygon_area(p)
        surface_area += area
        if dot_n > 0.0 and not is_prot:
            projected += area * dot_n
        cut = clip_polygon(p,vertical,toward*plane)
        if len(cut) >= 3 and toward*normal[2] < 0:
            _paint_polygon(mask,cut[::toward,:2],origin,pitch)
    # A small bevel contributes only its actual axial area. No opposing
    # surface, disconnected patch or protected triangle can be credited.
    if curved and projected < (.70 if strong else .35)*surface_area:
        return 0.
    if strong and projected < (.55 if curved else .8)*math.pi*r*r:
        return 0.
    if shallow and projected > 0:
        measured["projected"] = min(math.pi*r*r,projected)
    mask &= engine.rasterize_slice(plane,origin,pitch,size,size)
    y,x = np.nonzero(mask)
    if not len(x):
        return 0.
    xy = origin+(np.column_stack((x,y))+.5)*pitch
    limit = bounds-np.maximum(plane*normals[:,2],previous*normals[:,2])
    # Chunk the half-space evaluation to bound scratch storage on large disks.
    inside = np.concatenate([((chunk@normals[:,:2].T)<=limit).all(1)
                             for chunk in np.array_split(xy,math.ceil(len(xy)/512))])
    mask[y[~inside],x[~inside]] = False
    labels, count = ndimage.label(mask)
    if not count:
        return 0.
    area = float(np.bincount(labels.ravel())[1:].max()*pitch**2)
    if shallow and (not sealed or area < max(.00015,.005*math.pi*r*r)):
        measured["plane_area"] = min(area,projected)
    if not sealed or area < max(.00015,(.08 if strong else .005)*math.pi*r*r):
        return 0.
    if measured is not None:
        measured["projected"] = min(math.pi*r*r, projected)
    return min(math.pi*r*r, projected, area)


def first_layer_parent(engine,stack,bed,layer,island,verified):
    """Resolve a raster split only with an actual build-plane connection.

    The older component must have a verified route *before* this birth.
    Trace the same 4-connected XY patch backwards and strip the scanline
    rasterizer's one-pixel rounding band. Never inspect a later merge.
    """
    if island.comp_key is None or island.source!="raster":
        return None
    li,label = island.comp_key
    if li<=0:
        return None
    z = bed.bed_z+(math.floor((island.z-bed.bed_z)/layer-.5+1e-8)+1.5)*layer
    if abs(stack["zs"][li]-z)>1e-6 or abs(stack["dz_mm"]-layer)>1e-6:
        return None
    pitch,size = .003,641
    origin = island.point[:2]-pitch*size/2
    def section(plane):
        pixels = engine.rasterize_slice(plane,origin,pitch,size,size)
        return ndimage.binary_erosion(pixels,structure=np.ones((1,3),bool))
    current,count = ndimage.label(section(z))
    center = current[size//2,size//2]
    if not count or not center:
        return None
    # The seed must project to the recorded coarse label, not a nearby one.
    ix,iy = np.floor((island.point[:2]-stack["origin_xy"])/stack["pixel_mm"]).astype(int)
    if not (0<=ix<stack["nx"] and 0<=iy<stack["ny"] and stack["layer_labels"][li][iy,ix]==label):
        return None
    patch = current==center
    minimum = math.inf
    for offset in range(1,min(5,li)+1):
        previous,_ = ndimage.label(section(z-offset*layer))
        region,count = ndimage.label(patch & (previous>0))
        if not count:
            return None
        chosen = 1+np.bincount(region.ravel())[1:].argmax()
        joint = region==chosen
        minimum = min(minimum,float(joint.sum()*pitch*pitch))
        if minimum<.00015 or not ndimage.binary_erosion(joint).any():
            return None
        patch = previous==previous.flat[joint.argmax()]
        # Test the older label's actual sample centres against the fine mask.
        labels = stack["layer_labels"][li-offset]
        px = stack["pixel_mm"]
        lo = np.maximum(0,np.ceil((origin-stack["origin_xy"])/px-.5).astype(int))
        hi = np.minimum(labels.shape[::-1],np.ceil((origin+pitch*size-stack["origin_xy"])/px-.5).astype(int))
        y,x = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
        a,b = np.floor((stack["origin_xy"]+(np.column_stack([x.ravel(),y.ravel()])+.5)*px-origin)/pitch).astype(int).T
        values = labels[y,x].ravel()[patch[b,a]]
        ids,counts = np.unique(values,return_counts=True)
        for host,n in zip(ids,counts):
            key = li-offset,int(host)
            if n>=3 and key in verified:
                return dict(host_key=key,first_plane_mm=float(z),min_overlap_mm2=minimum,
                            layers=offset,pixel_mm=pitch)
    return None
