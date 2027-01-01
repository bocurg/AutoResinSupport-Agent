"""Two-pin repair with a private collision index and no speculative live writes."""
from dataclasses import replace
import math
import numpy as np

from .birth_footprint import _adjacency, _connected, _tangent_walk
from .structure import SupportIndex, members


def _walk_faces(engine, surfaces, neighbor, face_at):
    p,n = neighbor.point,neighbor.normal
    face = face_at(p,n)
    if face is None:
        return set()
    ids = np.unique(engine._segment_candidates(p-.42,p+.42))
    allowed = {i for i in ids if surfaces.shell_id[i]==surfaces.shell_id[face]
               and surfaces.closed_faces[i] and surfaces.labels[i]!="PROTECTED"
               and engine.tri_normals[i]@n >= .96}
    if face not in allowed:
        return set()
    return _connected(face,_adjacency(engine,ids),allowed)


def connected_birth(engine, surfaces, original, point, normal, face_at):
    """Independently validate even sites obtained outside relocations()."""
    faces = _walk_faces(engine, surfaces, original, face_at)
    if face_at(point, normal) not in faces:
        return False
    return (np.array_equal(original.point, point) or
            _tangent_walk(engine.tris[sorted(faces)], original.normal, original.point, point))


def relocations(engine, surfaces, neighbor, target, face_at, *, tight=False):
    p,n = neighbor.point,neighbor.normal
    faces = _walk_faces(engine, surfaces, neighbor, face_at)
    if not faces:
        return
    triangles = engine.tris[sorted(faces)]
    tangent = p-target.point
    tangent = tangent-n*(n@tangent)
    if np.linalg.norm(tangent)<1e-8:
        tangent = np.cross(n,np.eye(3)[np.argmin(abs(n))])
    tangent /= np.linalg.norm(tangent)
    angles = np.arange(16)*math.pi/8 if tight else (0.,.52,-.52,1.05,-1.05,1.57,-1.57)
    steps = (.06,.10) if tight else (.16,.20,.26,.31,.35)
    for phi in angles:
        d = tangent*math.cos(phi)+np.cross(n,tangent)*math.sin(phi)
        for distance in steps:
            start = p+d*distance+.08*n
            hit = engine.ray_hit_face(start,-n,t_min=1e-6,max_dist=.16)
            if not hit or hit[1] not in faces:
                continue
            q = start-hit[0]*n
            if steps[0]-1e-8 <= math.dist(q,p) <= steps[-1]+1e-8 and _tangent_walk(triangles,n,p,q):
                yield q,engine.tri_normals[hit[1]]


def plan_pair(target, neighbor, owner, index, alternatives, solve, gap):
    """Solve the tight birth first. Callers commit only a complete returned pair."""
    trial = SupportIndex()
    for i,parts in index.parts.items():
        if i != owner:
            trial.put(i,parts,i in index.guards)
    a = solve(replace(target), trial)
    if a is None or trial.conflicts(members(a.spec)):
        return None
    trial.put(owner,members(a.spec),True)
    for pt,n in alternatives:
        if math.dist(pt,a.point) < gap+(a.tip_diam+.14)/2:
            continue
        b = solve(replace(neighbor,point=pt,normal=n,spec=None), trial)
        if b is None or trial.conflicts(members(b.spec)):
            continue
        if math.dist(a.point,b.point)-(a.tip_diam+b.tip_diam)/2 >= gap:
            return a,b
    return None
