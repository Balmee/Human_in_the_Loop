"""Estimate stereo intrinsics/extrinsics from paired metric calibration-board views."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def calibrate(spec):
    captures = spec.get("captures")
    size = spec.get("image_size_px")
    if not isinstance(captures, list) or len(captures) < 6:
        raise ValueError("at least six paired board poses are needed for a stereo calibration")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("image_size_px must be [width, height] in pixels")
    object_points, left_points, right_points = [], [], []
    for i, capture in enumerate(captures):
        world = np.asarray(capture.get("object_points_m"), dtype=np.float32)
        left = np.asarray(capture.get("camera1_pixels"), dtype=np.float32)
        right = np.asarray(capture.get("camera2_pixels"), dtype=np.float32)
        if (world.ndim != 2 or world.shape[1] != 3 or len(world) < 10 or
                left.shape != (len(world), 2) or right.shape != (len(world), 2) or
                not np.isfinite(world).all() or not np.isfinite(left).all() or
                not np.isfinite(right).all()):
            raise ValueError(f"capture {i} needs at least 10 paired finite 3D/pixel points")
        object_points.append(world.reshape(-1, 1, 3))
        left_points.append(left.reshape(-1, 1, 2))
        right_points.append(right.reshape(-1, 1, 2))
    image_size = tuple(size)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-9)
    rms1, k1, d1, _, _ = cv2.calibrateCamera(object_points, left_points, image_size, None, None,
                                              criteria=criteria)
    rms2, k2, d2, _, _ = cv2.calibrateCamera(object_points, right_points, image_size, None, None,
                                              criteria=criteria)
    stereo_rms, k1, d1, k2, d2, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
        object_points, left_points, right_points, k1, d1, k2, d2, image_size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
    p1 = k1 @ np.column_stack((np.eye(3), np.zeros(3)))
    p2 = k2 @ np.column_stack((rotation, translation.reshape(3)))
    return {"coordinate_frame": "camera1_metric", "image_size_px": size,
            "camera1_matrix": k1.tolist(), "camera1_distortion": d1.reshape(-1).tolist(),
            "camera2_matrix": k2.tolist(), "camera2_distortion": d2.reshape(-1).tolist(),
            "camera2_rotation_from_camera1": rotation.tolist(),
            "camera2_translation_from_camera1_m": translation.reshape(-1).tolist(),
            "projection_matrices": [p1.tolist(), p2.tolist()],
            "camera1_rms_px": float(rms1), "camera2_rms_px": float(rms2),
            "stereo_rms_px": float(stereo_rms),
            "capture_count": len(captures), "held_out_metric_validation": False,
            "note": "Validate with separate surveyed non-coplanar controls before reconstruction."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = calibrate(json.loads(args.input.read_text(encoding="utf-8-sig")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Stereo calibration fit RMS: {result['stereo_rms_px']:.3f} px (held-out validation required)")
