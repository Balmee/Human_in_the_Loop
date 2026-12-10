"""Uncertainty-aware continuous ball collision ordering against moving triangle meshes.

Meshes use one shared metric coordinate frame and fixed triangle topology. Vertex
positions are linearly interpolated between timestamped poses. Spatial error fields
are conservative bounds in metres; pixel-derived bounds can be supplied by
stereo_reconstruction.py. This is a geometry pipeline, not a vision tracker.
"""
import argparse
import json
import math
from pathlib import Path


def finite(value, name, *, minimum=None, strict=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and (value <= minimum if strict else value < minimum):
        op = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {op} {minimum}")
    return float(value)


def vector3(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain three coordinates")
    return tuple(finite(v, name) for v in value)


def point_triangle_distance(point, a, b, c):
    """Euclidean distance from a point to a closed triangle (Ericson regions)."""
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    ap = tuple(y - x for x, y in zip(a, point))
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return norm(ap)
    bp = tuple(y - x for x, y in zip(b, point))
    d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return norm(bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return norm(tuple(point[i] - (a[i] + v * ab[i]) for i in range(3)))
    cp = tuple(y - x for x, y in zip(c, point))
    d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return norm(cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return norm(tuple(point[i] - (a[i] + w * ac[i]) for i in range(3)))
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return norm(tuple(point[i] - (b[i] + w * (c[i] - b[i])) for i in range(3)))
    denominator = 1 / (va + vb + vc)
    v, w = vb * denominator, vc * denominator
    closest = tuple(a[i] + ab[i] * v + ac[i] * w for i in range(3))
    return norm(tuple(point[i] - closest[i] for i in range(3)))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a):
    return math.sqrt(dot(a, a))


def load_track(rows, field, *, mesh_faces=None):
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError(f"{field} must contain at least two keyframes")
    result = []
    for i, row in enumerate(rows):
        time = finite(row.get("t_ms"), f"{field}[{i}].t_ms")
        if i and time <= result[-1][0]:
            raise ValueError(f"{field} timestamps must increase strictly")
        if mesh_faces is None:
            position = vector3(row.get("xyz_m"), f"{field}[{i}].xyz_m")
            error = finite(row.get("position_error_bound_m"),
                           f"{field}[{i}].position_error_bound_m", minimum=0)
            result.append((time, position, error))
        else:
            vertices = row.get("vertices_m")
            if not isinstance(vertices, list) or not vertices:
                raise ValueError(f"{field}[{i}].vertices_m must be a nonempty list")
            vertices = tuple(vector3(v, f"{field}[{i}].vertices_m") for v in vertices)
            if i and len(vertices) != len(result[-1][1]):
                raise ValueError(f"{field} must keep a fixed vertex count")
            if max(max(face) for face in mesh_faces) >= len(vertices):
                raise ValueError(f"{field} triangle index exceeds the vertex count")
            if any(norm(cross(tuple(y - x for x, y in zip(vertices[b], vertices[a])),
                              tuple(y - x for x, y in zip(vertices[c], vertices[a])))) <= 1e-10
                   for a, b, c in mesh_faces):
                raise ValueError(f"{field}[{i}] contains a degenerate mesh triangle")
            error = finite(row.get("pose_error_bound_m"),
                           f"{field}[{i}].pose_error_bound_m", minimum=0)
            result.append((time, vertices, error))
    return result


def validate_mesh(mesh, name):
    faces = mesh.get("triangles")
    if not isinstance(faces, list) or not faces:
        raise ValueError(f"{name}.triangles must contain triangle indices")
    parsed = []
    for i, face in enumerate(faces):
        if not isinstance(face, list) or len(face) != 3 or any(type(v) is not int for v in face):
            raise ValueError(f"{name}.triangles[{i}] must contain three integer indices")
        if min(face) < 0 or len(set(face)) != 3:
            raise ValueError(f"{name}.triangles[{i}] has invalid indices")
        parsed.append(tuple(face))
    edge_counts = {}
    for a, b, c in parsed:
        for left, right in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((left, right)))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    if any(count != 2 for count in edge_counts.values()):
        raise ValueError(f"{name} must be a closed triangle mesh (every edge used twice)")
    return parsed


def mesh_distance(point, vertices, faces):
    triangles = [tuple(vertices[index] for index in face) for face in faces]
    distance = min(point_triangle_distance(point, *triangle) for triangle in triangles)
    if distance <= 1e-10:
        return 0.0
    direction = (1.0, 0.3713906763541037, 0.5291502622129182)
    crossings = 0
    for a, b, c in triangles:
        edge1 = tuple(b[i] - a[i] for i in range(3))
        edge2 = tuple(c[i] - a[i] for i in range(3))
        h = cross(direction, edge2)
        determinant = dot(edge1, h)
        if abs(determinant) < 1e-12:
            continue
        inverse = 1 / determinant
        offset = tuple(point[i] - a[i] for i in range(3))
        u = inverse * dot(offset, h)
        if u < -1e-10 or u > 1 + 1e-10:
            continue
        q = cross(offset, edge1)
        v = inverse * dot(direction, q)
        if v < -1e-10 or u + v > 1 + 1e-10:
            continue
        ray_t = inverse * dot(edge2, q)
        if ray_t > 1e-10:
            crossings += 1
    return 0.0 if crossings % 2 else distance


def segment_contact_interval(t0, t1, ball0, ball1, body0, body1, faces,
                             threshold_possible_m, threshold_guaranteed_m, time_tolerance_ms):
    """Bound earliest contact using a Lipschitz distance bound and subdivision."""
    ball_speed = norm(tuple(b - a for a, b in zip(ball0[1], ball1[1])))
    body_speed = max(norm(tuple(b - a for a, b in zip(va, vb)))
                     for va, vb in zip(body0[1], body1[1]))
    lipschitz = ball_speed + body_speed  # metres per normalized segment fraction

    def distance(fraction):
        point = tuple(a + fraction * (b - a) for a, b in zip(ball0[1], ball1[1]))
        vertices = tuple(tuple(a + fraction * (b - a) for a, b in zip(va, vb))
                         for va, vb in zip(body0[1], body1[1]))
        return mesh_distance(point, vertices, faces)

    d0, d1 = distance(0.0), distance(1.0)
    width_t = t1 - t0
    possible = None
    guaranteed_fraction = 0.0 if d0 <= threshold_guaranteed_m else None
    # Left-first subdivision returns the earliest unresolved possible-contact bracket.
    stack = [(0.0, 1.0, d0, d1, 0)]
    nodes = 0
    while stack:
        a, b, da, db, depth = stack.pop()
        nodes += 1
        if nodes > 100_000:
            raise RuntimeError("collision interval subdivision budget exhausted")
        lower = min(da, db) - lipschitz * (b - a) / 2
        if lower > threshold_possible_m:
            continue
        if (b - a) * width_t <= time_tolerance_ms or depth >= 40:
            possible = (a, b)
            break
        mid = (a + b) / 2
        dm = distance(mid)
        if guaranteed_fraction is None and dm <= threshold_guaranteed_m:
            guaranteed_fraction = mid
        # Stack right first so left is processed first.
        stack.append((mid, b, dm, db, depth + 1))
        stack.append((a, mid, da, dm, depth + 1))
    if guaranteed_fraction is None and d1 <= threshold_guaranteed_m:
        guaranteed_fraction = 1.0
    possible_ms = None if possible is None else (t0 + possible[0] * width_t,
                                                  t0 + possible[1] * width_t)
    guaranteed_ms = None if guaranteed_fraction is None else t0 + guaranteed_fraction * width_t
    return possible_ms, guaranteed_ms


def object_contact(ball, body_track, faces, name, radius_m, time_error_ms, time_tolerance_ms):
    possible_bounds, guaranteed_by = [], None
    for ball0, ball1, body0, body1 in zip(
            ball, ball[1:], body_track, body_track[1:], strict=False):
        t0, t1 = ball0[0], ball1[0]
        if body0[0] != t0 or body1[0] != t1:
            raise ValueError("ball and object keyframes must share identical timestamps")
        spatial_error = max(ball0[2], ball1[2]) + max(body0[2], body1[2])
        possible, guaranteed = segment_contact_interval(
            t0, t1, ball0, ball1, body0, body1, faces,
            radius_m + spatial_error, radius_m - spatial_error, time_tolerance_ms)
        if possible is not None:
            possible_bounds.append((possible[0] - time_error_ms, possible[1] + time_error_ms))
        if guaranteed is not None:
            t = guaranteed + time_error_ms
            guaranteed_by = t if guaranteed_by is None else min(guaranteed_by, t)
    earliest = min(possible_bounds, key=lambda pair: pair[0]) if possible_bounds else None
    return {"object": name, "earliest_possible_interval_ms": earliest,
            "guaranteed_by_ms": guaranteed_by,
            "spatial_error_bound_policy": "ball plus mesh pose bounds, summed conservatively",
            "time_error_bound_ms": time_error_ms}


def evaluate(spec):
    if spec.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    delivery_id = spec.get("delivery_id")
    if not isinstance(delivery_id, str) or not delivery_id.strip():
        raise ValueError("delivery_id must be a nonempty string")
    if not isinstance(spec.get("coordinate_frame"), str) or not spec["coordinate_frame"].strip():
        raise ValueError("coordinate_frame must name the shared metric frame")
    radius = finite(spec.get("ball_radius_m"), "ball_radius_m", minimum=0, strict=True)
    time_error = finite(spec.get("alignment_error_bound_ms"),
                        "alignment_error_bound_ms", minimum=0)
    tolerance = finite(spec.get("time_tolerance_ms", 0.1),
                       "time_tolerance_ms", minimum=0, strict=True)
    ball = load_track(spec.get("ball_keyframes"), "ball_keyframes")
    objects = {}
    for name in ("BAT", "PAD"):
        raw = spec.get("objects", {}).get(name)
        if not isinstance(raw, dict):
            raise ValueError(f"objects.{name} is required")
        faces = validate_mesh(raw, f"objects.{name}")
        track = load_track(raw.get("keyframes"), f"objects.{name}.keyframes", mesh_faces=faces)
        objects[name] = (track, faces)
    times = [row[0] for row in ball]
    if any([row[0] for row in objects[name][0]] != times for name in objects):
        raise ValueError("ball, bat and pad must have keyframes at the same timestamps")
    contacts = {
        name: object_contact(ball, track, faces, name,
                             radius, time_error, tolerance)
        for name, (track, faces) in objects.items()
    }
    bat, pad = contacts["BAT"], contacts["PAD"]
    result = "UNCERTAIN"
    if bat["earliest_possible_interval_ms"] is None and pad["earliest_possible_interval_ms"] is None:
        result = "NO_COLLISION_IN_HORIZON"
    elif (bat["guaranteed_by_ms"] is not None and
          (pad["earliest_possible_interval_ms"] is None or
           bat["guaranteed_by_ms"] < pad["earliest_possible_interval_ms"][0])):
        result = "PREDICTED_BAT_FIRST"
    elif (pad["guaranteed_by_ms"] is not None and
          (bat["earliest_possible_interval_ms"] is None or
           pad["guaranteed_by_ms"] < bat["earliest_possible_interval_ms"][0])):
        result = "PREDICTED_PAD_FIRST"
    quality = spec.get("evidence_quality", {})
    required = ("metric_calibration_passed", "frame_sync_verified",
                "geometry_registered", "precontact_ball_track_only")
    blockers = [f"{field}_missing_or_false" for field in required if quality.get(field) is not True]
    if not spec.get("pose_source"):
        blockers.append("pose_source_missing")
    if blockers:
        result = "UNCERTAIN"
    return {"delivery_id": delivery_id, "schema_version": 1,
            "model": "moving_triangle_mesh_finite_ball_v1",
            "coordinate_frame": spec["coordinate_frame"],
            "measured_video_evidence": not blockers,
            "class": result, "abstention_reasons": blockers,
            "contact_bounds": contacts,
            "horizon_ms": [times[0], times[-1]],
            "uncertainty": {"spatial_error_policy": "conservative sum of per-keyframe bounds",
                            "alignment_error_bound_ms": time_error,
                            "time_tolerance_ms": tolerance}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    value = json.loads(args.input.read_text(encoding="utf-8-sig"))
    result = evaluate(value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['delivery_id']}: {result['class']}")
