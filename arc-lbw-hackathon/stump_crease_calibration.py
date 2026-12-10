"""Audit provisional stump-plane calibration and bounce-based stereo timing."""
import json
from collections import Counter

import cv2
import numpy as np

from audit import ROOT, write_csv
from video_validation import read_csv

# Approximate image observations at frame 80. The six points are on the wicket plane.
STUMP_PIXELS = {
    "iphone15": [(709, 674), (726, 673), (747, 672), (700, 818), (720, 819), (739, 818)],
    "iphone17": [(1134, 582), (1152, 582), (1170, 583), (1136, 734), (1153, 735), (1170, 735)],
}


def stump_plane_probe(tables):
    # Illustrative geometry uses nominal height and provisional post-centre spacing.
    # The rows are plane coordinates (horizontal, vertical), not surveyed 3D control points.
    nominal = np.array([(x, y) for y in (.7112, 0) for x in (-.10, 0, .10)])
    world = np.c_[np.zeros(len(nominal)), nominal]
    rows = []
    for camera, picks in STUMP_PIXELS.items():
        image = np.array(picks)
        transform, _ = cv2.findHomography(nominal, image, method=0)
        projected = cv2.perspectiveTransform(nominal[None], transform)[0]
        residuals = np.linalg.norm(projected - image, axis=1)
        rows.append({"delivery": 12, "camera": camera, "frame": 80,
                     "stump_pixels": json.dumps(picks), "nominal_stump_height_m": .7112,
                     "provisional_stump_centre_spacing_m": .10,
                     "stump_world_affine_rank": int(np.linalg.matrix_rank(world[1:] - world[0])),
                     "stump_plane_fit_rms_px": float(np.sqrt(np.mean(residuals ** 2))),
                     "verified_shared_crease_control_points": 0,
                     "metric_camera_calibrated": False})
    write_csv(tables, "stump_plane_calibration_probe", rows)
    return rows


def dataset_gate(tables):
    landmarks = {(row["delivery"], row["camera"]): row for row in read_csv(tables / "video_sync_landmarks.csv")
                 if row["landmark"] == "first pitch bounce" and row["video_elapsed_start_s"]}
    rows = []
    for row in read_csv(tables / "stereo_dataset_feasibility.csv"):
        delivery = row["delivery"]
        a, b = (landmarks.get((delivery, camera)) for camera in ("iphone15", "iphone17"))
        item = {"delivery": delivery, "phone_clips_available": row["phone_clips_available"],
                "contact_marker_in_phone_clips": row["contact_marker_in_phone_clips"],
                "verified_metric_camera_pair": False, "collision_ran": False,
                "collision_result": "UNAVAILABLE", "bounce_offset_lower_ms": "",
                "bounce_offset_upper_ms": "", "bounce_offset_span_ms": "",
                "timing_status": "no_two_view_visible_bounce_bracket"}
        if a and b:
            lower = 1000 * (float(a["video_elapsed_start_s"]) - float(b["video_elapsed_end_s"]))
            upper = 1000 * (float(a["video_elapsed_end_s"]) - float(b["video_elapsed_start_s"]))
            item.update(bounce_offset_lower_ms=round(lower, 3), bounce_offset_upper_ms=round(upper, 3),
                        bounce_offset_span_ms=round(upper - lower, 3),
                        timing_status="local_bounce_offset_bracket_only")
        if row["phone_clips_available"] != "2":
            item["collision_blocker"] = "missing_second_phone_view"
        elif row["contact_marker_in_phone_clips"] != "2":
            item["collision_blocker"] = "no_two_view_contact_window"
        else:
            item["collision_blocker"] = "metric_camera_calibration_and_contact_frame_sync_unverified"
        rows.append(item)
    write_csv(tables, "stereo_collision_gate", rows)
    return rows


if __name__ == "__main__":
    tables = ROOT / "outputs/tables"
    for row in stump_plane_probe(tables):
        print(row["camera"], "stump-plane RMS pixels", round(row["stump_plane_fit_rms_px"], 2),
              "world rank", row["stump_world_affine_rank"])
    checks = dataset_gate(tables)
    print(dict(Counter(row["collision_blocker"] for row in checks)))
    print("Two-angle bounce brackets:", [(row["delivery"], row["bounce_offset_lower_ms"],
           row["bounce_offset_upper_ms"]) for row in checks if row["bounce_offset_span_ms"] != ""])
