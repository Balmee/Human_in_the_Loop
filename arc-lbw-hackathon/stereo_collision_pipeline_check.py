"""Synthetic end-to-end test: pixels -> stereo -> registered meshes -> collision order."""
import numpy as np

from collision_geometry import evaluate
from stereo_reconstruction import pixel, reconstruct
from register_mesh_poses import register_from_stereo


def cube():
    vertices = [[sx * .05, sy * .05, sz * .05]
                for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
             [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return vertices, faces


def main():
    cameras = [np.array([[1000, 0, 0, 0], [0, 1000, 0, 0], [0, 0, 1, 0]], dtype=float),
               np.array([[1000, 0, 0, -200], [0, 1000, 0, 0], [0, 0, 1, 0]], dtype=float)]
    controls = [[.1, .2, 2], [.3, -.2, 2.5], [-.2, .4, 3], [0, -.1, 2.2]]
    held_out = [{"name": str(i), "xyz_m": p,
                 "pixels": [pixel(camera, p).tolist() for camera in cameras]}
                for i, p in enumerate(controls)]
    vertices, faces = cube()
    names = ["m0", "m2", "m5", "m7"]
    ids = [0, 2, 5, 7]
    frame_pairs = []
    for t, bx, ball_x in ((100, .6, 0.0), (140, .6, 2.0)):
        point_map = {"ball": [ball_x, 0, 2.4]}
        for name, i in zip(names, ids, strict=True):
            local = np.asarray(vertices[i])
            point_map[name] = (local + np.array([bx, 0, 2.4])).tolist()
        # The pad is later down the path, with its own four tracked surface landmarks.
        for name, i in zip(names, ids, strict=True):
            local = np.asarray(vertices[i])
            point_map[f"pad_{name}"] = (local + np.array([1.5, 0, 2.4])).tolist()
        frame_pairs.append({"frame_indices": [t, t], "aligned_times_ms": [t, t],
                            "alignment_uncertainty_ms": .02,
                            "landmarks": {name: [pixel(camera, p).tolist() for camera in cameras]
                                          for name, p in point_map.items()}})
    reconstruction = reconstruct({"delivery": "end-to-end-synthetic",
        "coordinate_frame": "synthetic_metric", "projection_matrices": [c.tolist() for c in cameras],
        "max_reference_error_m": .003, "max_reprojection_px": .1,
        "max_frame_skew_ms": .1, "min_ray_angle_deg": 1,
        "uncertainty_bounds": {"pixel_error_bound_px": .005,
                               "camera_error_bound_m": .0001,
                               "max_landmark_speed_m_s": 60},
        "held_out_reference_points": held_out, "frame_pairs": frame_pairs})
    templates = {"template_vertices_local_m": vertices, "triangles": faces,
                 "template_error_bound_m": .001}
    registration = {"ball_radius_m": .036, "alignment_error_bound_ms": .1,
                    "max_frame_skew_ms": .1, "max_pose_rms_error_m": .002,
                    "max_pose_residual_m": .003, "pose_source": "synthetic paired pixel tracks",
                    "frame_sync_verified": True, "precontact_ball_track_only": True,
                    "objects": {
                        "BAT": {**templates, "landmarks_local_m": {
                            name: vertices[i] for name, i in zip(names, ids, strict=True)}},
                        "PAD": {**templates, "landmarks_local_m": {
                            f"pad_{name}": vertices[i] for name, i in zip(names, ids, strict=True)}}}}
    geometry = register_from_stereo({"reconstruction_output": reconstruction,
                                     "registration": registration})
    result = evaluate(geometry)
    assert result["class"] == "PREDICTED_BAT_FIRST", result
    bad_registration = {**registration, "frame_sync_verified": False}
    unverified = register_from_stereo({"reconstruction_output": reconstruction,
                                       "registration": bad_registration})
    assert evaluate(unverified)["class"] == "UNCERTAIN"
    print("PASS: calibrated pixels through uncertainty-aware first-contact ordering")


if __name__ == "__main__":
    main()
