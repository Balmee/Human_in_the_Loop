"""Run the submission smoke checks without reading test deliveries or video."""
import json
import subprocess
import sys
from pathlib import Path

from live_arc import evaluate
from swept_sphere import Volume, predict


def check_live():
    measured_geometry = {"schema_version": 1, "model": "moving_triangle_mesh_finite_ball_v1",
                         "measured_video_evidence": True, "abstention_reasons": [],
                         "class": "PREDICTED_PAD_FIRST"}
    unverified_geometry = {**measured_geometry, "measured_video_evidence": False,
                           "abstention_reasons": ["frame_sync_verified_missing_or_false"]}
    uncalibrated_model = {"version": "synthetic", "intercept": 0, "weights": [0] * 7,
                          "mean": [0] * 7, "scale": [1] * 7, "score_threshold": 0.65}
    model_result = evaluate({"delivery_id": "synthetic-uncalibrated", "speed_mph": 50,
                             "bounce_t_ms": 1000, "contact_t_ms": 1100,
                             "pitched_xz_m": [3, 0], "contact_xyz_m": [1.8, .6, 0]},
                            uncalibrated_model)
    assert model_result["contact_class"] == "UNCERTAIN"
    assert model_result["contact_class_source"] == "ball_only_model"
    assert model_result["contact_model_score_calibrated"] is False
    assert model_result["contact_model_calibration_status"] == \
           "uncalibrated_no_session_level_calibration"
    samples = [
        {"delivery_id": "synthetic-complete", "speed_mph": 52,
         "release_t_ms": 500, "bounce_t_ms": 1000, "contact_t_ms": 1130,
         "pitched_xz_m": [3.5, 0.3], "contact_xyz_m": [1.8, 0.6, 0.1],
         "would_hit_stumps": True},
        {"delivery_id": "synthetic-partial", "would_hit_stumps": False},
        {"delivery_id": "synthetic-no-projection", "bounce_t_ms": 1000,
         "contact_t_ms": 900},
        {"delivery_id": "synthetic-geometry", "collision_geometry": measured_geometry},
        {"delivery_id": "synthetic-geometry-unverified", "collision_geometry": unverified_geometry},
    ]
    command = [sys.executable, str(Path(__file__).with_name("live_arc.py"))]
    result = subprocess.run(command, input="\n".join(json.dumps(row) for row in samples),
                            check=True, capture_output=True, text=True)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [row["delivery_id"] for row in rows] == [row["delivery_id"] for row in samples]
    assert rows[0]["bounce_to_tracked_contact_ms"] == 130
    assert rows[0]["arc_would_hit_stumps"] is True
    assert rows[1]["arc_would_hit_stumps"] is False
    assert "tracked_contact_marker_missing" in rows[1]["quality_flags"]
    assert "tracked_contact_precedes_bounce" in rows[2]["quality_flags"]
    assert "arc_stump_projection_unavailable" in rows[2]["quality_flags"]
    assert rows[3]["contact_class"] == "PAD_FIRST"
    assert rows[3]["contact_class_source"] == "registered_video_geometry"
    assert rows[4]["contact_class"] == "UNCERTAIN"
    assert rows[4]["contact_class_source"] == "registered_video_geometry"
    assert all(row["contact_class"] == "UNCERTAIN" and row["prototype_result"] == "INCONCLUSIVE"
               for row in rows[:3])


def check_geometry():
    ball = Volume((0, 0, 0), (2, 0, 0), 0.036)
    near = Volume((0.5, 0, 0), (0.5, 0, 0), 0.10)
    far = Volume((1.5, 0, 0), (1.5, 0, 0), 0.10)
    moving = Volume((0.5, 0.5, 0), (0.5, -1.5, 0), 0.10)
    miss = Volume((0.5, 0.5, 0), (1.5, 0.5, 0), 0.10)
    for bat, pad, expected in (
        (moving, far, "PREDICTED_BAT_FIRST"),
        (far, near, "PREDICTED_PAD_FIRST"),
        (near, near, "UNCERTAIN"),
        (None, near, "UNCERTAIN"),
        (miss, miss, "NO_COLLISION_IN_HORIZON"),
    ):
        assert predict(ball, bat, pad, 40, 0.03, 1)["class"] == expected


if __name__ == "__main__":
    check_live()
    check_geometry()
    print("PASS: synthetic live interface and geometry checks")
