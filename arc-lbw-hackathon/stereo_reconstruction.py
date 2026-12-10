"""Reconstruct stereo landmarks with known camera projections and explicit quality checks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

LANDMARKS = ("ball", "bat_top", "bat_bottom", "pad_top", "pad_bottom")


def pixel(camera, point):
    projected = camera @ np.r_[point, 1.0]
    if not np.isfinite(projected).all() or projected[2] <= 0:
        raise ValueError("point is behind a camera or has invalid depth")
    return projected[:2] / projected[2]


def triangulate(cameras, observations):
    observations = np.asarray(observations, dtype=float)
    if observations.shape != (2, 2) or not np.isfinite(observations).all():
        raise ValueError("two finite undistorted pixel observations are required")
    equations = np.array([value * camera[2] - camera[axis]
                          for camera, pair in zip(cameras, observations, strict=True)
                          for axis, value in enumerate(pair)])
    _, _, vh = np.linalg.svd(equations)
    if np.linalg.matrix_rank(equations) < 3 or abs(vh[-1, 3]) < 1e-12:
        raise ValueError("camera rays do not give a finite 3D point")
    world = vh[-1, :3] / vh[-1, 3]
    errors = [float(np.linalg.norm(pixel(camera, world) - pair))
              for camera, pair in zip(cameras, observations, strict=True)]
    # The inverse camera left blocks map pixel rays into the shared world frame.
    rays = [np.linalg.solve(camera[:, :3], np.r_[pair, 1.0])
            for camera, pair in zip(cameras, observations, strict=True)]
    cosine = abs(float(rays[0] @ rays[1] / (np.linalg.norm(rays[0]) * np.linalg.norm(rays[1]))))
    angle = math.degrees(math.acos(np.clip(cosine, 0, 1)))
    return world, max(errors), angle


def limit(spec, key):
    value = float(spec[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be positive and finite")
    return value


def reconstruct(spec):
    cameras = [np.asarray(matrix, dtype=float) for matrix in spec["projection_matrices"]]
    if len(cameras) != 2 or any(matrix.shape != (3, 4) or not np.isfinite(matrix).all() or
                                np.linalg.matrix_rank(matrix[:, :3]) != 3 for matrix in cameras):
        raise ValueError("two finite, calibrated 3x4 camera projection matrices are required")
    reprojection_limit = limit(spec, "max_reprojection_px")
    reference_limit = limit(spec, "max_reference_error_m")
    skew_limit = limit(spec, "max_frame_skew_ms")
    min_angle = limit(spec, "min_ray_angle_deg")
    calibration_checks = []
    for reference in spec["held_out_reference_points"]:
        point, error, angle = triangulate(cameras, reference["pixels"])
        known = np.asarray(reference["xyz_m"], dtype=float)
        if known.shape != (3,) or not np.isfinite(known).all():
            raise ValueError("reference point must have finite surveyed 3D coordinates")
        reference_error = float(np.linalg.norm(point - known))
        calibration_checks.append({"name": reference["name"], "error_m": reference_error,
                                   "reprojection_px": error, "ray_angle_deg": angle,
                                   "passed": reference_error <= reference_limit and
                                   error <= reprojection_limit and angle >= min_angle})
    # A spread of known points is needed to check metric scale and depth near contact.
    known_points = np.asarray([row["xyz_m"] for row in spec["held_out_reference_points"]])
    calibrated = (len(calibration_checks) >= 4 and
                  np.linalg.matrix_rank(known_points[1:] - known_points[0]) == 3 and
                  all(row["passed"] for row in calibration_checks))
    output = {"delivery": spec["delivery"], "coordinate_frame": spec["coordinate_frame"],
              "calibration_passed": bool(calibrated), "reference_checks": calibration_checks,
              "frame_pairs": []}
    for pair in spec["frame_pairs"]:
        times = np.asarray(pair["aligned_times_ms"], dtype=float)
        if times.shape != (2,) or not np.isfinite(times).all():
            raise ValueError("each pair requires two finite timestamps in a common clock")
        uncertainty = float(pair["alignment_uncertainty_ms"])
        if not math.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("alignment uncertainty must be finite and nonnegative")
        skew = abs(float(times[0] - times[1])) + uncertainty
        item = {"frame_indices": pair["frame_indices"], "aligned_times_ms": times.tolist(),
                "frame_skew_bound_ms": skew, "landmarks": {}}
        for name in LANDMARKS:
            points = pair["landmarks"].get(name)
            if not calibrated or skew > skew_limit or points is None:
                item["landmarks"][name] = {"status": "calibration_failed" if not calibrated else
                                           "timing_uncertain" if skew > skew_limit else "not_visible"}
                continue
            try:
                point, error, angle = triangulate(cameras, points)
            except ValueError as exc:
                item["landmarks"][name] = {"status": "triangulation_failed", "reason": str(exc)}
                continue
            accepted = error <= reprojection_limit and angle >= min_angle
            item["landmarks"][name] = {"status": "reconstructed" if accepted else "geometry_uncertain",
                                       "xyz_m": point.tolist() if accepted else None,
                                       "reprojection_px": error, "ray_angle_deg": angle}
        output["frame_pairs"].append(item)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text(encoding="utf-8-sig"))
    result = reconstruct(spec)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
