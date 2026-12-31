"""Physical bed, baked pad and printable contact patches (posed coordinates)."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage

from ..formats.chitubox_writer import StandaloneSupportTemplate


@lru_cache(maxsize=1)
def _template_dimensions():
    tpl = StandaloneSupportTemplate.from_bundled()
    disc = np.frombuffer(tpl.geometry_chunks[5], "<f4").reshape(-1, 3)
    z = disc[:, 2].astype(float) - tpl.base_bot_z
    r = np.linalg.norm(disc[:, :2] - tpl.raft_xy, axis=1).max()
    return (max(.4, tpl.base_top_z-tpl.base_bot_z), float(r), float(z.min()), float(z.max()))


@dataclass(frozen=True)
class BuildPlateContext:
    bed_z: float
    base_z: float
    base_top_z: float
    knee_min_z: float
    raft_radius: float
    raft_bottom: float
    raft_top: float
    clearance: float

    @classmethod
    def from_model(cls, min_z, z_lift_mm, clearance=.20):
        if not np.isfinite([min_z, z_lift_mm, clearance]).all() or min(z_lift_mm, clearance) < 0:
            raise ValueError("Invalid bed or lift")
        height, radius, lo, hi = _template_dimensions()
        bed = float(min_z-z_lift_mm)
        base = bed + 1.
        return cls(bed, base, base+height, base+height+.15, radius,
                   base+lo, base+hi, clearance)

    def clear(self, engine, xy, bot_radius, top_radius):
        """AABB rejection, then conservative axial and radial dilation of both solids."""
        gap = self.clearance
        if engine.z_min > self.base_top_z+gap:
            return True
        x, y = xy
        r = max(bot_radius, top_radius, self.raft_radius)+gap
        low = np.array([x-r, y-r, self.raft_bottom-gap])
        high = np.array([x+r, y+r, self.base_top_z+gap])
        ids = engine._segment_candidates(low, high)
        if not ((engine.tri_max[ids] >= low) & (engine.tri_min[ids] <= high)).all(1).any():
            return True
        pad = self.raft_radius+gap
        if not engine.envelope_clear([x,y,self.raft_bottom-gap], [x,y,self.raft_top+gap], pad, pad):
            return False
        # Constant end collars keep the expanded taper conservative near its wide end.
        if not engine.envelope_clear([x,y,self.base_z], [x,y,self.base_top_z],
                                     bot_radius+gap, top_radius+gap):
            return False
        if gap:
            for z, sign, radius in ((self.base_z, -1, bot_radius), (self.base_top_z, 1, top_radius)):
                if not engine.envelope_clear([x,y,z], [x,y,z+sign*gap], radius+gap, radius+gap):
                    return False
        return True

    def direct_roots(self, engine, stack, layer):
        """Map only coplanar bed polygons to connected, loadable first slices."""
        if abs(engine.z_min-self.bed_z) > 1e-6 or not len(stack["zs"]):
            return {}
        ids = np.flatnonzero((engine.tri_normals[:,2] < -.99999) &
                             (engine.tri_max[:,2] <= self.bed_z+1e-5))
        if not len(ids):
            return {}
        px = stack["pixel_mm"]
        labels = stack["layer_labels"][0]
        origin = stack["origin_xy"]
        mask = np.zeros_like(labels, bool)
        # Pixel centres inside actual bed triangles. The ordinary first coarse
        # slice alone can include an object floating a fraction of a layer up.
        for face in ids:
            t = (engine.tris[face,:,:2] - origin)/px - .5
            x0, y0 = np.ceil(t.min(0)).astype(int)
            x1, y1 = np.floor(t.max(0)).astype(int)
            if x1 < x0 or y1 < y0:
                continue
            y, x = np.ogrid[y0:y1+1, x0:x1+1]
            view = mask[y0:y1+1, x0:x1+1]
            inside = np.ones_like(view)
            for a, b in zip(t, np.roll(t, -1, axis=0)):
                inside &= (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]) <= 1e-8
            view |= inside
        for z in np.arange(self.bed_z+layer*.5, stack["zs"][0]+1e-8, layer):
            mask &= engine.rasterize_slice(z, origin, px, stack["nx"], stack["ny"])
        roots = {}
        for label in np.unique(labels[mask]):
            if not label:
                continue
            connected, count = ndimage.label(mask & (labels == label))
            for i in range(1, count+1):
                patch = connected == i
                area = float(patch.sum()*px**2)
                # Reject a single pixel, line contact, or weak pinhole.
                if area < max(.04, 6*px**2) or not ndimage.binary_erosion(patch).any():
                    continue
                y, x = np.nonzero(patch)
                center = origin + np.array([x.mean()+.5, y.mean()+.5])*px
                key = (0, int(label))
                if key not in roots or area > roots[key][0]:
                    roots[key] = (area, np.r_[center, self.bed_z])
        return roots
