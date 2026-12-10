"""Register local BAT/PAD triangle meshes to synchronized 3D landmark tracks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from collision_geometry import validate_mesh


def number(value, name, minimum=0):
    if type(value) not in (float, int) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return float(value)


def vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 3D point")
    return result


def fit_rigid(local_points, world_points):
    local = np.asarray(local_points, dtype=float)
    world = np.asarray(world_points, dtype=float)
    if local.shape != world.shape or local.ndim != 2 or local.shape[1] != 3 or len(local) < 3:
        raise ValueError("Each object pose needs at least three paired 3D landmarks")
    local_center, world_center = local.mean(axis=0), world.mean(axis=0)
    x, y = local - local_center, world - world_center
    if np.linalg.matrix_rank(x, tol=1e-9) < 2 or np.linalg.matrix_rank(y, tol=1e-9) < 2:
        raise ValueError("Pose landmarks must be non-collinear in both coordinate frames")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = world_center - rotation @ local_center
    fitted = (rotation @ local.T).T + translation
    residuals = np.linalg.norm(fitted - world, axis=1)
    return rotation, translation, residuals


def register(spec):
    if spec.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    max_rms = number(spec.get("max_pose_rms_error_m"), "max_pose_rms_error_m")
    max_residual = number(spec.get("max_pose_residual_m"), "max_pose_residual_m")
    time_error = number(spec.get("alignment_error_bound_ms"), "alignment_error_bound_ms")
    ball_track = spec.get("ball_keyframes")
    if not isinstance(ball_track, list) or len(ball_track) < 2:
        raise ValueError("ball_keyframes needs at least two pre-contact 3D samples")
    ball_times = [number(row.get("t_ms"), "ball t_ms") for row in ball_track]
    if any(b <= a for a, b in zip(ball_times, ball_times[1:])):
        raise ValueError("ball timestamps must increase strictly")
    objects, diagnostics, all_registered = {}, {}, True
    for name in ("BAT", "PAD"):
        raw = spec.get("objects", {}).get(name)
        if not isinstance(raw, dict):
            raise ValueError(f"objects.{name} is required")
        vertices = np.asarray(raw.get("template_vertices_local_m"), dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError(f"{name} template vertices must be finite local 3D points")
        faces = validate_mesh({"triangles": raw.get("triangles")}, f"objects.{name}")
        if max(max(face) for face in faces) >= len(vertices):
            raise ValueError(f"{name} triangle index exceeds template vertex count")
        template_error = number(raw.get("template_error_bound_m"), f"{name}.template_error_bound_m")
        frame_rows = raw.get("frames")
        if not isinstance(frame_rows, list) or [number(row.get("t_ms"), f"{name} t_ms")
                                                 for row in frame_rows] != ball_times:
            raise ValueError(f"{name} pose frames must align exactly with ball keyframe times")
        keyframes, frame_checks = [], []
        for i, frame in enumerate(frame_rows):
            observations = frame.get("landmarks")
            if not isinstance(observations, list):
                raise ValueError(f"{name} frame {i} needs paired local/world landmarks")
            local, world, errors = [], [], []
            for j, mark in enumerate(observations):
                local.append(vector(mark.get("local_xyz_m"), f"{name} frame {i} local landmark {j}"))
                world.append(vector(mark.get("world_xyz_m"), f"{name} frame {i} world landmark {j}"))
                errors.append(number(mark.get("world_error_bound_m"),
                                     f"{name} frame {i} landmark {j} error"))
            rotation, translation, residuals = fit_rigid(local, world)
            rms = float(np.sqrt(np.mean(residuals ** 2)))
            max_fit_residual = float(residuals.max())
            passed = rms <= max_rms and max_fit_residual <= max_residual
            all_registered &= passed
            # Add source point and template errors conservatively to the rigid-fit residual.
            pose_error = max(errors) + max_fit_residual + template_error
            world_vertices = (rotation @ vertices.T).T + translation
            keyframes.append({"t_ms": ball_times[i], "vertices_m": world_vertices.tolist(),
                              "pose_error_bound_m": pose_error})
            frame_checks.append({"t_ms": ball_times[i], "landmark_count": len(local),
                                 "rms_residual_m": rms,
                                 "max_residual_m": max_fit_residual,
                                 "pose_error_bound_m": pose_error, "passed": passed})
        objects[name] = {"triangles": [list(face) for face in faces], "keyframes": keyframes}
        diagnostics[name] = frame_checks
    output = {"schema_version": 1, "delivery_id": spec["delivery_id"],
              "coordinate_frame": spec["coordinate_frame"], "pose_source": spec["pose_source"],
              "ball_radius_m": number(spec.get("ball_radius_m"), "ball_radius_m", minimum=1e-12),
              "alignment_error_bound_ms": time_error,
              "time_tolerance_ms": number(spec.get("time_tolerance_ms", 0.1), "time_tolerance_ms",
                                           minimum=1e-12),
              "ball_keyframes": ball_track, "objects": objects,
              "evidence_quality": {
                  "metric_calibration_passed": spec.get("metric_calibration_passed") is True,
                  "frame_sync_verified": spec.get("frame_sync_verified") is True,
                  "geometry_registered": all_registered,
                  "precontact_ball_track_only": spec.get("precontact_ball_track_only") is True},
              "pose_registration": diagnostics,
              "pose_registration_passed": all_registered}
    return output


def register_from_stereo(wrapper):
    """Convert stereo-reconstructed landmark tracks into moving collision meshes."""
    reconstruction = wrapper.get("reconstruction_output")
    metadata = wrapper.get("registration")
    if not isinstance(reconstruction, dict) or not isinstance(metadata, dict):
        raise ValueError("supply reconstruction_output and registration objects")
    if not reconstruction.get("uncertainty_inputs_complete"):
        raise ValueError("stereo output lacks complete pixel/camera/synchronization bounds")
    pairs = reconstruction.get("frame_pairs", [])
    if len(pairs) < 2:
        raise ValueError("at least two stereo frame pairs are required")
    times, ball_keyframes = [], []
    for i, pair in enumerate(pairs):
        aligned = pair.get("aligned_times_ms", [])
        if len(aligned) != 2:
            raise ValueError(f"stereo frame {i} lacks a two-camera aligned time")
        times.append(sum(float(t) for t in aligned) / 2)
        ball = pair.get("landmarks", {}).get("ball", {})
        if ball.get("status") != "reconstructed" or ball.get("xyz_error_bound_m") is None:
            raise ValueError(f"ball track is incomplete or unbounded at stereo frame {i}")
        ball_keyframes.append({"t_ms": times[-1], "xyz_m": ball["xyz_m"],
                               "position_error_bound_m": ball["xyz_error_bound_m"]})
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("stereo frame-pair times must increase strictly")
    maximum_skew = number(metadata["max_frame_skew_ms"], "max_frame_skew_ms")
    frame_skews = [number(pair.get("frame_skew_bound_ms"), f"frame {i} skew")
                   for i, pair in enumerate(pairs)]
    sync_passed = (metadata.get("frame_sync_verified") is True and
                   max(frame_skews) <= maximum_skew)
    local_spec = {"schema_version": 1, "delivery_id": str(reconstruction["delivery"]),
                  "coordinate_frame": reconstruction["coordinate_frame"],
                  "pose_source": metadata.get("pose_source", "stereo_reconstructed_landmarks"),
                  "ball_radius_m": metadata["ball_radius_m"],
                  "alignment_error_bound_ms": metadata["alignment_error_bound_ms"],
                  "time_tolerance_ms": metadata.get("time_tolerance_ms", 0.1),
                  "max_pose_rms_error_m": metadata["max_pose_rms_error_m"],
                  "max_pose_residual_m": metadata["max_pose_residual_m"],
                  "metric_calibration_passed": reconstruction.get("calibration_passed") is True,
                  "frame_sync_verified": sync_passed,
                  "precontact_ball_track_only": metadata.get("precontact_ball_track_only") is True,
                  "ball_keyframes": ball_keyframes, "objects": {}}
    for name in ("BAT", "PAD"):
        template = metadata["objects"][name]
        local_spec["objects"][name] = {
            "template_vertices_local_m": template["template_vertices_local_m"],
            "triangles": template["triangles"],
            "template_error_bound_m": template["template_error_bound_m"], "frames": []}
        landmarks = template["landmarks_local_m"]
        for i, pair in enumerate(pairs):
            rows = []
            for landmark_name, local_point in landmarks.items():
                world = pair.get("landmarks", {}).get(landmark_name, {})
                if world.get("status") != "reconstructed" or world.get("xyz_error_bound_m") is None:
                    raise ValueError(f"{name} landmark {landmark_name} is missing or unbounded at frame {i}")
                rows.append({"local_xyz_m": local_point, "world_xyz_m": world["xyz_m"],
                             "world_error_bound_m": world["xyz_error_bound_m"]})
            local_spec["objects"][name]["frames"].append({"t_ms": times[i], "landmarks": rows})
    return register(local_spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    value = json.loads(args.input.read_text(encoding="utf-8-sig"))
    result = register_from_stereo(value) if "reconstruction_output" in value else register(value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['delivery_id']}: mesh registration " +
          ("passed" if result["pose_registration_passed"] else "failed quality gate"))
