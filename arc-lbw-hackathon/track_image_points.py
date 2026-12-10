"""Reviewable seeded optical-flow tracking of ball/bat/pad image points in one view."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def track_pair(previous_gray, current_gray, previous_points, max_fb_error_px, max_lk_error):
    """Track points one frame, with forward/backward consistency diagnostics."""
    points = np.asarray(previous_points, dtype=np.float32).reshape(-1, 1, 2)
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    forward, status_f, error_f = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, points, None, **options)
    if forward is None or status_f is None:
        return [{"pixel": None, "status": "lost_forward", "fb_error_px": None,
                 "lk_error": None} for _ in previous_points]
    backward, status_b, _ = cv2.calcOpticalFlowPyrLK(
        current_gray, previous_gray, forward, None, **options)
    result = []
    height, width = current_gray.shape[:2]
    for i, original in enumerate(points[:, 0, :]):
        fb = (float(np.linalg.norm(backward[i, 0] - original))
              if backward is not None and status_b is not None and status_b[i, 0] else math.inf)
        lk = float(error_f[i, 0]) if error_f is not None else math.inf
        candidate = forward[i, 0]
        in_frame = 0 <= candidate[0] < width and 0 <= candidate[1] < height
        ok = bool(status_f[i, 0] and in_frame and
                  fb <= max_fb_error_px and lk <= max_lk_error)
        result.append({"pixel": forward[i, 0].astype(float).tolist() if ok else None,
                       "status": "tracked" if ok else "out_of_frame_or_forward_backward_error",
                       "fb_error_px": fb if math.isfinite(fb) else None,
                       "lk_error": lk if math.isfinite(lk) else None})
    return result


def read_gray(capture, frame_index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = capture.read()
    if not ok:
        raise RuntimeError(f"Cannot decode frame {frame_index}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def track_direction(capture, reference_gray, seeds, reference, stop, step,
                    max_fb_error_px, max_lk_error):
    observations = []
    previous_gray = reference_gray
    names = list(seeds)
    previous_points = [seeds[name] for name in names]
    active = [True] * len(names)
    for frame_index in range(reference + step, stop + step, step):
        current_gray = read_gray(capture, frame_index)
        tracked = track_pair(previous_gray, current_gray, previous_points,
                             max_fb_error_px, max_lk_error)
        for i, name in enumerate(names):
            if not active[i]:
                observations.append({"frame_index": frame_index, "landmark": name,
                                     "pixel": None, "status": "not_reinitialized",
                                     "fb_error_px": None, "lk_error": None})
                continue
            item = tracked[i]
            observations.append({"frame_index": frame_index, "landmark": name, **item})
            if item["pixel"] is None:
                active[i] = False
            else:
                previous_points[i] = item["pixel"]
        previous_gray = current_gray
    return observations


def track_video(spec):
    source = Path(spec["video"])
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reference = spec["reference_frame_index"]
        first, last = spec["first_frame_index"], spec["last_frame_index"]
        if not (type(first) is int and type(last) is int and type(reference) is int and
                0 <= first <= reference <= last < count):
            raise ValueError("Frame range must contain the reference and fit inside the video")
        seeds = spec.get("landmarks")
        if not isinstance(seeds, dict) or not seeds:
            raise ValueError("landmarks must map names to seed [u,v] pixel coordinates")
        for name, pixel in seeds.items():
            if (not isinstance(pixel, list) or len(pixel) != 2 or
                    any(type(v) not in (float, int) or not math.isfinite(v) for v in pixel) or
                    not (0 <= pixel[0] < width and 0 <= pixel[1] < height)):
                raise ValueError(f"Invalid seed coordinate for {name}")
        max_fb = float(spec.get("max_forward_backward_error_px", 1.5))
        max_lk = float(spec.get("max_lk_error", 40.0))
        if not math.isfinite(max_fb) or max_fb <= 0 or not math.isfinite(max_lk) or max_lk <= 0:
            raise ValueError("Tracking error gates must be positive finite values")
        reference_gray = read_gray(capture, reference)
        result = [{"frame_index": reference, "landmark": name, "pixel": value,
                   "status": "manual_seed", "fb_error_px": None, "lk_error": None}
                  for name, value in seeds.items()]
        result.extend(track_direction(capture, reference_gray, seeds, reference, last, 1,
                                      max_fb, max_lk))
        result.extend(track_direction(capture, reference_gray, seeds, reference, first, -1,
                                      max_fb, max_lk))
        result.sort(key=lambda row: (row["frame_index"], row["landmark"]))
        distortion = spec.get("distortion")
        camera = spec.get("camera_matrix")
        if (distortion is None) != (camera is None):
            raise ValueError("camera_matrix and distortion must be provided together")
        if camera is not None:
            matrix = np.asarray(camera, dtype=float)
            coeffs = np.asarray(distortion, dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.isfinite(coeffs).all():
                raise ValueError("Invalid camera intrinsics or distortion coefficients")
            valid = [row for row in result if row["pixel"] is not None]
            points = np.asarray([row["pixel"] for row in valid], dtype=float).reshape(-1, 1, 2)
            undistorted = cv2.undistortPoints(points, matrix, coeffs, P=matrix).reshape(-1, 2)
            for row, point in zip(valid, undistorted, strict=True):
                row["undistorted_pixel"] = point.tolist()
        return {"video": str(source), "camera": spec.get("camera"),
                "reference_frame_index": reference, "frame_range": [first, last],
                "tracking_method": "pyramidal_lucas_kanade_forward_backward",
                "pixel_error_is_calibrated_bound": False, "manual_review_required": True,
                "observations": result}
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text(encoding="utf-8-sig"))
    result = track_video(spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Tracked {len(result['observations'])} frame/landmark observations; review all statuses")
