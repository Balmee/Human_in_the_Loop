"""Run the submission smoke checks without reading test deliveries or video."""
import json
import subprocess
import sys
from pathlib import Path

from swept_sphere import Volume, predict


def check_live():
    samples = [
        {"delivery_id": "synthetic-complete", "speed_mph": 52,
         "release_t_ms": 500, "bounce_t_ms": 1000, "contact_t_ms": 1130,
         "pitched_xz_m": [3.5, 0.3], "contact_xyz_m": [1.8, 0.6, 0.1],
         "would_hit_stumps": True},
        {"delivery_id": "synthetic-partial", "would_hit_stumps": False},
        {"delivery_id": "synthetic-no-projection", "bounce_t_ms": 1000,
         "contact_t_ms": 900},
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
    assert all(row["contact_class"] == "UNCERTAIN" and row["prototype_result"] == "INCONCLUSIVE"
               for row in rows)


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
