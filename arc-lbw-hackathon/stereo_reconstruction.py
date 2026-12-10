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


def triangulation_error_bound(cameras, observations, pixel_error_bound_px):
    """First-order metric error bound for bounded per-coordinate pixel errors."""
    observations = np.asarray(observations, dtype=float)
    baseline, _, _ = triangulate(cameras, observations)
    epsilon = 0.01
    jacobian = np.empty((3, 4))
    for column in range(4):
        shifted = observations.copy()
        shifted.flat[column] += epsilon
        perturbed, _, _ = triangulate(cameras, shifted)
        jacobian[:, column] = (perturbed - baseline) / epsilon
    # Four pixel coordinates each have an absolute error <= e, so their joint
    # Euclidean error is <= 2e. The spectral norm maps that ball into metres.
    return float(np.linalg.norm(jacobian, ord=2) * 2 * pixel_error_bound_px)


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
    uncertainty = spec.get("uncertainty_bounds", {})
    pixel_error = uncertainty.get("pixel_error_bound_px")
    camera_error = uncertainty.get("camera_error_bound_m")
    max_speed = uncertainty.get("max_landmark_speed_m_s")
    uncertainty_complete = all(value is not None for value in (pixel_error, camera_error, max_speed))
    if uncertainty_complete:
        pixel_error = finite_limit = float(pixel_error)
        camera_error = float(camera_error)
        max_speed = float(max_speed)
        if (not math.isfinite(finite_limit) or finite_limit <= 0 or
                not math.isfinite(camera_error) or camera_error < 0 or
                not math.isfinite(max_speed) or max_speed < 0):
            raise ValueError("uncertainty_bounds need positive pixel error and nonnegative metric/speed bounds")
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
    observed_camera_error = max((row["error_m"] for row in calibration_checks), default=math.inf)
    if uncertainty_complete and camera_error < observed_camera_error:
        uncertainty_complete = False
        uncertainty_status = "camera_error_bound_below_held_out_reference_error"
    else:
        uncertainty_status = "complete" if uncertainty_complete else "bounds_missing"
    output = {"delivery": spec["delivery"], "coordinate_frame": spec["coordinate_frame"],
              "calibration_passed": bool(calibrated), "reference_checks": calibration_checks,
              "uncertainty_inputs_complete": uncertainty_complete,
              "uncertainty_status": uncertainty_status,
              "uncertainty_bounds": uncertainty if uncertainty_complete else None,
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
        landmark_names = sorted(set(LANDMARKS) | set(pair["landmarks"]))
        for name in landmark_names:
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
            if accepted:
                if uncertainty_complete:
                    pixel_bound = triangulation_error_bound(cameras, points, pixel_error)
                    motion_bound = max_speed * skew / 1000
                    item["landmarks"][name]["xyz_error_bound_m"] = (
                        pixel_bound + camera_error + motion_bound)
                    item["landmarks"][name]["error_components_m"] = {
                        "pixel_localization_linearized_bound": pixel_bound,
                        "camera_model_bound": camera_error,
                        "asynchronous_motion_bound": motion_bound}
                else:
                    item["landmarks"][name]["xyz_error_bound_m"] = None
                    item["landmarks"][name]["uncertainty_status"] = uncertainty_status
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
