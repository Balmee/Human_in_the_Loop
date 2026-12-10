"""Synthetic rigid registration check and collision-pipeline handoff."""
import numpy as np
import math

from collision_geometry import evaluate
from live_arc import evaluate as evaluate_live
from register_mesh_poses import register


def cube():
    vertices = [[sx * .05, sy * .05, sz * .05]
                for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
             [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return vertices, faces


def main():
    vertices, faces = cube()
    selected = [0, 2, 5, 7]
    def object_spec(center_x):
        frames = []
        for t in (0, 40):
            theta = .05 if t else 0.0
            rotation = np.array([[np.cos(theta), -np.sin(theta), 0],
                                 [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
            translation = np.array([center_x, 0, 0])
            local = np.asarray([vertices[i] for i in selected])
            world = (rotation @ local.T).T + translation
            frames.append({"t_ms": t, "landmarks": [
                {"local_xyz_m": l.tolist(), "world_xyz_m": w.tolist(),
                 "world_error_bound_m": 0.002} for l, w in zip(local, world, strict=True)]})
        return {"template_vertices_local_m": vertices, "triangles": faces,
                "template_error_bound_m": 0.001, "frames": frames}

    spec = {"schema_version": 1, "delivery_id": "registration-test",
            "coordinate_frame": "synthetic_metric", "pose_source": "synthetic_landmarks",
            "ball_radius_m": .036, "alignment_error_bound_ms": 1,
            "time_tolerance_ms": .05, "max_pose_rms_error_m": .005,
            "max_pose_residual_m": .005, "metric_calibration_passed": True,
            "frame_sync_verified": True, "precontact_ball_track_only": True,
            "ball_keyframes": [{"t_ms": 0, "xyz_m": [0, 0, 0], "position_error_bound_m": .002},
                               {"t_ms": 40, "xyz_m": [2, 0, 0], "position_error_bound_m": .002}],
            "objects": {"BAT": object_spec(.6), "PAD": object_spec(1.5)}}
    prepared = register(spec)
    assert prepared["pose_registration_passed"], prepared["pose_registration"]
    assert prepared["evidence_quality"]["geometry_registered"]
    assert math.isclose(prepared["objects"]["BAT"]["keyframes"][0]["pose_error_bound_m"], .003,
                        abs_tol=1e-10)
    result = evaluate(prepared)
    assert result["class"] == "PREDICTED_BAT_FIRST", result
    live = evaluate_live({"delivery_id": "registration-test", "collision_geometry": result})
    assert live["contact_class"] == "BAT_FIRST"
    assert live["contact_class_source"] == "registered_video_geometry"
    bad_pose = {**spec, "objects": {**spec["objects"], "BAT": object_spec(.6)}}
    bad_pose["objects"]["BAT"]["frames"][0]["landmarks"][0]["world_xyz_m"][1] += .1
    rejected = register(bad_pose)
    assert not rejected["pose_registration_passed"]
    assert evaluate(rejected)["class"] == "UNCERTAIN"
    print("PASS: rigid mesh registration, pose-error propagation and collision handoff")


if __name__ == "__main__":
    main()
