"""Synthetic engineering checks for the moving-mesh collision-order pipeline."""
from collision_geometry import evaluate, mesh_distance, point_triangle_distance


def cube(center_x, center_y=0.0, center_z=0.0, half=0.05):
    vertices = [[center_x + sx * half, center_y + sy * half, center_z + sz * half]
                for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
             [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return vertices, faces


def case(bat_x, pad_x, *, ball_y=0.0, pose_error=0.005, alignment_error=1.0):
    bat, faces = cube(bat_x)
    pad, pad_faces = cube(pad_x)
    assert faces == pad_faces
    def pose(vertices):
        return [{"t_ms": t, "vertices_m": vertices, "pose_error_bound_m": pose_error}
                for t in (0.0, 40.0)]
    return {"schema_version": 1, "delivery_id": "synthetic", "coordinate_frame": "test_m",
            "pose_source": "synthetic_ground_truth", "ball_radius_m": 0.036,
            "alignment_error_bound_ms": alignment_error, "time_tolerance_ms": 0.05,
            "evidence_quality": {"metric_calibration_passed": True, "frame_sync_verified": True,
                                  "geometry_registered": True, "precontact_ball_track_only": True},
            "ball_keyframes": [{"t_ms": 0.0, "xyz_m": [0, ball_y, 0], "position_error_bound_m": 0.005},
                               {"t_ms": 40.0, "xyz_m": [2, ball_y, 0], "position_error_bound_m": 0.005}],
            "objects": {"BAT": {"triangles": faces, "keyframes": pose(bat)},
                        "PAD": {"triangles": pad_faces, "keyframes": pose(pad)}}}


def main():
    assert abs(point_triangle_distance((0.25, 0.25, 1), (0, 0, 0), (1, 0, 0), (0, 1, 0)) - 1) < 1e-12
    vertices, faces = cube(0)
    assert mesh_distance((0, 0, 0), vertices, faces) == 0
    assert mesh_distance((1, 0, 0), vertices, faces) > 0.8
    bat_first = evaluate(case(0.6, 1.5))
    pad_first = evaluate(case(1.5, 0.6))
    overlap = evaluate(case(0.6, 0.65))
    near_miss = evaluate(case(0.6, 1.5, ball_y=0.3))
    large_clock_error = evaluate(case(0.6, 1.5, alignment_error=12.0))
    assert bat_first["class"] == "PREDICTED_BAT_FIRST", bat_first
    assert pad_first["class"] == "PREDICTED_PAD_FIRST", pad_first
    assert overlap["class"] == "UNCERTAIN", overlap
    assert near_miss["class"] == "NO_COLLISION_IN_HORIZON", near_miss
    assert large_clock_error["class"] == "UNCERTAIN", large_clock_error
    assert bat_first["contact_bounds"]["BAT"]["earliest_possible_interval_ms"] is not None
    assert bat_first["contact_bounds"]["BAT"]["guaranteed_by_ms"] is not None
    assert bat_first["contact_bounds"]["BAT"]["guaranteed_by_ms"] < \
           bat_first["contact_bounds"]["PAD"]["earliest_possible_interval_ms"][0]
    blocked = case(0.6, 1.5)
    blocked["evidence_quality"]["frame_sync_verified"] = False
    blocked_result = evaluate(blocked)
    assert blocked_result["class"] == "UNCERTAIN" and not blocked_result["measured_video_evidence"]
    assert "frame_sync_verified_missing_or_false" in blocked_result["abstention_reasons"]
    moving = case(1.5, -2.0)
    moving["ball_keyframes"] = [
        {"t_ms": 0.0, "xyz_m": [1, 0, 0], "position_error_bound_m": 0.005},
        {"t_ms": 40.0, "xyz_m": [1, 0, 0], "position_error_bound_m": 0.005}]
    verts = moving["objects"]["BAT"]["keyframes"][0]["vertices_m"]
    moving["objects"]["BAT"]["keyframes"] = [
        {"t_ms": 0.0, "vertices_m": [[x - 0.5, y + 0.5, z] for x, y, z in verts],
         "pose_error_bound_m": 0.005},
        {"t_ms": 40.0, "vertices_m": [[x - 0.5, y - 0.5, z] for x, y, z in verts],
         "pose_error_bound_m": 0.005}]
    moving_result = evaluate(moving)
    assert moving_result["class"] == "PREDICTED_BAT_FIRST", moving_result
    bat_only = case(0.6, 1.5)
    bat_only["objects"]["PAD"]["keyframes"] = [
        {"t_ms": t, "vertices_m": [[x, y + 0.5, z] for x, y, z in verts],
         "pose_error_bound_m": 0.005} for t in (0.0, 40.0)]
    assert evaluate(bat_only)["class"] == "PREDICTED_BAT_FIRST"
    print("PASS: moving meshes, finite radius, uncertainty bounds, ordering and quality gates")


if __name__ == "__main__":
    main()
