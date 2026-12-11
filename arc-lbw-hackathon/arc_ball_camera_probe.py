"""Pilot stereo calibration from the visible ball track and Arc's 3D positions."""
import json
import sqlite3
from contextlib import closing

import numpy as np

from audit import ROOT, write_csv
from native_review import frame_elapsed_s
from video_validation import read_csv

# HSV centroids checked against the native-frame sequences. Frames 210 onward
# are excluded from camera fitting to keep the contact sequence out of calibration.
VIDEO_POINTS = {
 "iphone15": [(1474.9,673.7),(1409.2,712.6),(1349.9,750.6),(1291,785.7),(1243,819.5),
              (1195.7,852),(1151.8,881.9),(1117,882.6),(1089,854.4),(1063.3,829.8),
              (1040.1,808.1),(1016,787.6),(996,769.4),(1005,767.7),(1018.1,772.2),(1031.7,775.9)],
 "iphone17": [(75.3,632),(170.7,667.4),(261.4,699.7),(343.1,732.8),(420.9,765.1),
              (493.5,796.3),(561.6,824),(623.6,852.8),(668.1,826),(706.4,797.1),
              (744.2,768.9),(777.4,744),(810.6,720.6),(835.2,707.8),(844.3,712.5),(856.1,719.4)],
}


def normalize(points):
    center = points.mean(axis=0)
    scale = np.sqrt(points.shape[1]) / np.mean(np.linalg.norm(points - center, axis=1))
    matrix = np.eye(points.shape[1] + 1)
    matrix[:-1, :-1] *= scale
    matrix[:-1, -1] = -scale * center
    return (points - center) * scale, matrix


def fit_camera(world, pixels):
    x, transform_world = normalize(world)
    uv, transform_image = normalize(pixels)
    x = np.c_[x, np.ones(len(x))]
    zero = np.zeros_like(x)
    system = np.vstack((np.c_[x, zero, -uv[:, :1] * x], np.c_[zero, x, -uv[:, 1:] * x]))
    _, _, vectors = np.linalg.svd(system)
    camera = np.linalg.solve(transform_image, vectors[-1].reshape(3, 4)) @ transform_world
    if np.median((np.c_[world, np.ones(len(world))] @ camera.T)[:, 2]) < 0:
        camera = -camera
    return camera


def reprojection(camera, world, pixels):
    projected = np.c_[world, np.ones(len(world))] @ camera.T
    if np.any(projected[:, 2] <= 1e-10):
        return np.full(len(world), np.inf)
    return np.linalg.norm(projected[:, :2] / projected[:, 2:] - pixels, axis=1)


def virtual_uv(points):
    """Project Arc coordinates into the demo's fixed virtual camera."""
    eye = np.array([9., 8., 20.])
    forward = np.array([10., 1., 0.]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    delta = points - eye
    depth = delta @ forward
    depth[depth <= 0] = np.nan
    return 800 * (delta @ np.stack([right, down]).T) / depth[:, None] + [480, 180]


def bounce_estimate(time, vertical_pixels):
    approaching = np.polyfit(time[2:7], vertical_pixels[2:7], 1)
    departing = np.polyfit(time[8:12], vertical_pixels[8:12], 1)
    return float((departing[1] - approaching[1]) / (approaching[0] - departing[0]))


def main():
    tables = ROOT / "outputs/tables"
    clips = {r["camera"]: r for r in read_csv(tables / "video_audit.csv") if r["delivery"] == "12"}
    bounces = {r["camera"]: r for r in read_csv(tables / "video_sync_landmarks.csv")
               if r["delivery"] == "12" and r["landmark"] == "first pitch bounce"}
    path = ROOT.parent / "lbw.sqlite"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        origin, onset = [db.execute("SELECT t_ms FROM samples WHERE delivery=12 AND idx=?", (i,)).fetchone()[0]
                         for i in (328, 329)]
        points = db.execute("""
            SELECT t_ms, AVG(x), AVG(y), AVG(z) FROM samples
            WHERE delivery=12 AND is_valid_location=1 AND t_ms BETWEEN ? AND ?
              AND x IS NOT NULL AND y IS NOT NULL AND z IS NOT NULL
            GROUP BY t_ms ORDER BY t_ms
        """, (origin-300, origin+260)).fetchall()
    arc = np.array(points)
    arc[:, 0] -= origin
    train = np.array([i for i in range(12) if i not in (2, 10)])
    hold = np.array([2, 10])
    contact = np.arange(12, 16)
    results, correspondences = [], []
    for camera, measurements in VIDEO_POINTS.items():
        pixels = np.array(measurements)
        times = 1000 * frame_elapsed_s(ROOT.parent / clips[camera]["file"])[198:214]
        mark = bounces[camera]
        low = -1000 * float(mark["video_elapsed_end_s"])
        high = onset - origin - 1000 * float(mark["video_elapsed_start_s"])
        estimates = []
        for correction in np.linspace(low, high, 145):
            world = np.column_stack([np.interp(times + correction, arc[:, 0], axis)
                                     for axis in arc[:, 1:].T])
            p = fit_camera(world[train], pixels[train])
            errors = reprojection(p, world, pixels)
            estimates.append((np.mean(errors[train]**2), correction, world, errors))
        candidates = [item for item in estimates if np.isfinite(item[0])]
        if not candidates:
            raise RuntimeError(f"No finite trial camera for {camera}")
        loss, correction, world, errors = min(candidates, key=lambda item: item[0])
        singular = np.linalg.svd(world[train] - world[train].mean(axis=0), compute_uv=False)
        near = [t for mse, t, _, _ in candidates if mse <= loss + 4]
        results.append({"camera": camera, "fit_points": len(train), "held_out_precontact_points": len(hold),
                        "visible_bounce_image_estimate_ms": bounce_estimate(times, pixels[:, 1]),
                        "bounce_allowed_offset_span_ms": high-low,
                        "near_best_offset_span_ms": max(near)-min(near),
                        "fit_rms_px": float(np.sqrt(loss)),
                        "held_out_precontact_rms_px": float(np.sqrt(np.mean(errors[hold]**2))),
                        "excluded_contact_sequence_rms_px": float(np.sqrt(np.mean(errors[contact]**2))),
                        "smallest_largest_track_axis_ratio": float(singular[-1]/singular[0]),
                        "metric_calibration_verified": False, "contact_geometry_verified": False})
        for i, (uv, xyz, error) in enumerate(zip(pixels, world, errors, strict=True)):
            correspondences.append({"camera": camera, "frame": i+198, "pixel_u": uv[0],
                                    "pixel_v": uv[1], "clip_pts_ms": times[i],
                                    "fit_role": "train" if i in train else "held_out" if i in hold else "contact_excluded",
                                    "paired_arc_point_m": json.dumps(xyz.tolist()),
                                    "reprojection_error_px": error})
    write_csv(tables, "delivery_12_arc_camera_probe", results)
    write_csv(tables, "delivery_12_arc_camera_pairs", correspondences)
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
