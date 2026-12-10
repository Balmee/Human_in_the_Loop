"""Continuous finite-radius sweep against linearly moving spherical proxy volumes."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Volume:
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    radius_m: float


def first_intersection(ball, body, radius_m):
    offset = [a - b for a, b in zip(ball.start, body.start)]
    step = [(a - b) - initial for a, b, initial in zip(ball.end, body.end, offset)]
    a = sum(x * x for x in step)
    half_b = sum(x * y for x, y in zip(offset, step))
    c = sum(x * x for x in offset) - radius_m ** 2
    if c <= 0:
        return 0.0
    discriminant = half_b ** 2 - a * c
    if a == 0 or half_b >= 0 or discriminant < 0:
        return None
    fraction = c / (-half_b + math.sqrt(discriminant))
    return fraction if fraction <= 1 else None


def sweep_bounds(ball, body, horizon_ms, separation_error_m):
    """Return earliest possible and guaranteed-by times under a bounded relative error."""
    if (not math.isfinite(horizon_ms) or horizon_ms <= 0 or
            not math.isfinite(separation_error_m) or separation_error_m < 0):
        raise ValueError("Supply a positive horizon and nonnegative finite error bound")
    for volume in (ball, body):
        if not math.isfinite(volume.radius_m) or volume.radius_m <= 0 or any(
            len(position) != 3 or not all(math.isfinite(value) for value in position)
            for position in (volume.start, volume.end)
        ):
            raise ValueError("Supply finite 3D endpoints and positive radii")
    combined = ball.radius_m + body.radius_m
    possible = first_intersection(ball, body, combined + separation_error_m)
    inner = combined - separation_error_m
    guaranteed = first_intersection(ball, body, inner) if inner > 0 else None
    return tuple(None if fraction is None else fraction * horizon_ms
                 for fraction in (possible, guaranteed))


def predict(ball, bat, pad, horizon_ms, separation_error_m, timing_error_ms):
    if not math.isfinite(timing_error_ms) or timing_error_ms < 0:
        raise ValueError("Supply nonnegative finite timing uncertainty")
    if any(volume is None for volume in (ball, bat, pad)):
        return {"class": "UNCERTAIN", "reason": "missing_registered_geometry"}
    bounds = {}
    for name, body in (("BAT", bat), ("PAD", pad)):
        possible, guaranteed = sweep_bounds(ball, body, horizon_ms, separation_error_m)
        bounds[name] = (None if possible is None else max(0, possible - timing_error_ms),
                        None if guaranteed is None else guaranteed + timing_error_ms)
    result = "NO_COLLISION_IN_HORIZON" if all(v[0] is None for v in bounds.values()) else "UNCERTAIN"
    for name, other in (("BAT", "PAD"), ("PAD", "BAT")):
        latest, alternate = bounds[name][1], bounds[other][0]
        if latest is not None and latest <= horizon_ms and (alternate is None or latest < alternate):
            result = f"PREDICTED_{name}_FIRST"
    return {"class": result, "horizon_ms": horizon_ms, "contact_bounds_ms": bounds}
