"""v075 contact accounting and branch-local planning. Distances are in mm."""
from collections import defaultdict
import math


def rescue_sizes(ceiling, epic, *, reliable=False):
    # Never carry a reduced diameter into a subsequent independent trial.
    return tuple(dict.fromkeys(min(ceiling, d) for d in
                              (((.16,) if reliable else (.16, .15)) if epic else (.16, .14))))


def rescue_depths(maximum):
    return tuple(d for d in (.008, .006) if maximum is None or d <= maximum)


def set_areas(pin, early, mature, layer):
    disk = math.pi*(pin.tip_diam/2)**2
    pin.early_bearing_area = max(0., min(early, mature, disk))
    pin.mature_bearing_area = max(0., min(mature, disk))
    pin.early_until = float(pin.point[2])+max(.12, 3*layer)


def weak(pin):
    return bool(pin.apex or pin.bridge or pin.footprint or
                (pin.rescue_depth_limit is not None and pin.rescue_depth_limit <= .010))


def risky_runs(rows, branch, dz, cfg):
    """Track consecutive slices only on a continuing lineage, never by label id."""
    state = {}
    diagnostics = {}
    targets = {}
    for key, info, pins, cap, drop in rows:
        root = branch[key]
        prior, extreme, deficit, thin, area = state.get(root, (-2, 0, 0, 0, 0.))
        if prior != key[0]-1:
            extreme = deficit = thin = 0
            area = 0.
        live = [p for p in pins if not p.plate_area]
        isolated = bool(live) and len(live) == len(pins)
        fragile = isolated and all(weak(p) for p in live)
        reach = min((math.dist(info.centroid_xy, p.point[:2]) for p in live), default=0.)
        span = max(info.bbox_xy[2]-info.bbox_xy[0], info.bbox_xy[3]-info.bbox_xy[1])
        cantilever = (isolated and info.area_mm2 < 3 and len(live) == 1 and
                      (reach >= cfg.weak_reach_mm or span >= 2*cfg.weak_reach_mm))
        extreme = extreme+1 if isolated and cap < .10 else 0
        deficit = deficit+1 if isolated and cap < .25 else 0
        thin = thin+1 if isolated and cap < .45 and (fragile or cantilever) else 0
        state[root] = key[0], extreme, deficit, thin, info.area_mm2
        row = diagnostics.setdefault(root, dict(branch=root, min_margin=None,
            extreme_mm=0., deficit_mm=0., weak_mm=0., max_reach_mm=0., triggers=[]))
        if row["min_margin"] is None or cap < row["min_margin"]:
            row.update(min_margin=cap, worst=key)
        for name, value in (("extreme_mm", extreme*dz), ("deficit_mm", deficit*dz),
                            ("weak_mm", thin*dz), ("max_reach_mm", reach)):
            row[name] = max(row[name], value)
        reason = None
        if extreme*dz >= cfg.extreme_height_mm-1e-9:
            reason = "extreme"
        elif deficit*dz >= cfg.deficit_height_mm-1e-9:
            reason = "deficit"
        elif thin*dz >= cfg.deficit_height_mm-1e-9:
            reason = "weak_birth" if fragile else "cantilever"
        elif (cfg.epic and isolated and info.area_mm2 >= .5 and cap < .75
              and (fragile or drop or (area and info.area_mm2 > area*1.05))):
            reason = "epic_growth"
        if reason:
            if reason not in row["triggers"]:
                row["triggers"].append(reason)
            targets[key] = reason
    return targets, diagnostics


def refresh(pin, by_key, current, key, children, demands, shares):
    """Propagate a retroactive pin through splits and merges to this live plane.

    Later planes inherit current. Sharing of existing pins is independent of
    this addition. Earlier planes are replayed by the post-placement audit.
    """
    frontier = {pin.comp_key}
    for _ in range(key[0]-pin.comp_key[0]):
        frontier = {child for parent in frontier for child in children.get(parent, ())}
    if key not in frontier:
        raise ValueError("relay outside target ancestry")
    by_key.setdefault(pin.comp_key, []).append(pin)
    total = sum(demands[k] for k in sorted(frontier))
    for child in frontier:
        current[child][id(pin)] = pin
    if total > demands[key]:
        shares[id(pin)] = demands[key]/total
    return total


def ancestors(comps, key, steps):
    seen = frontier = {key}
    for _ in range(steps):
        frontier = {parent for child in frontier for parent in comps[child].parent_keys}
        if not frontier:
            break
        seen = seen | frontier
    return seen


def build_children(comps):
    children = defaultdict(list)
    for key, info in comps.items():
        for parent in info.parent_keys:
            children[parent].append(key)
    return children



def weak_seat_rank(item):
    measured, sp = item[:2]
    return (measured.get("plane_area",0.), measured["projected"], sp.penetration_mm)


def credit_weak_seat(pin, measured, layer):
    # No printed overlap means zero early credit. An unsealed contact never
    # receives more credit than a marginal (0.00015 mm²) seat, even later.
    early = min(.00005, measured.get("plane_area",0.))
    set_areas(pin,early,min(.00015,measured["projected"]),layer)


def expanded_flank(reason):
    return reason in ("extreme","weak_birth")


def relay_spacing(reason, active):
    if expanded_flank(reason) and len(active)==1 and weak(next(iter(active.values()))):
        return .45
    return .65


def epic_grades(nz, thickness, limit, relief):
    strong = ()
    if relief and thickness >= .66 and nz <= -.58 and limit >= .22:
        ceiling = min(limit,.28) if nz <= -.70 else .22
        strong = tuple(dict.fromkeys((ceiling,min(.24,ceiling),.22)))
    small = tuple(d for d in (.18,.16) if d <= limit)
    return strong,small
