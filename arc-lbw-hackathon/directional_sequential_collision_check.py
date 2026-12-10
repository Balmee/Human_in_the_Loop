"""Synthetic engineering checks for the independent DSCM components."""
import math

from directional_sequential_collision import (
    classify_contact_order, detect_candidate_events, normalize_lateral,
    project_pinhole, viewing_ray,
)


def trajectory(changes):
    points = []
    velocity = [1.0, 0.0, 0.0]
    position = [0.0, 0.0, 0.0]
    for i in range(31):
        t = i * 5.0
        for change_t, delta in changes:
            if math.isclose(t, change_t):
                velocity = [velocity[j] + delta[j] for j in range(3)]
        if i:
            position = [position[j] + velocity[j] * 0.005 for j in range(3)]
        points.append({"t_ms": t, "xyz_m": list(position)})
    return points


def main():
    single = detect_candidate_events(trajectory([(75.0, [2.0, 0.0, 0.0])]), window_ms=100)
    two = detect_candidate_events(trajectory([(60.0, [2.0, 0.0, 0.0]),
                                               (100.0, [0.0, 2.0, 0.0])]), window_ms=100)
    assert single["candidate_events"]
    assert two["candidate_events"]
    assert classify_contact_order([])["classification"] == "UNKNOWN"
    assert classify_contact_order([
        {"verified": True, "contact": "PAD", "time_ms": 10, "time_error_ms": 1},
        {"verified": True, "contact": "BAT", "time_ms": 30, "time_error_ms": 1},
    ])["classification"] == "PAD_FIRST"
    assert classify_contact_order([
        {"verified": True, "contact": "PAD", "time_ms": 10, "time_error_ms": 5},
        {"verified": True, "contact": "BAT", "time_ms": 15, "time_error_ms": 5},
    ])["classification"] == "UNKNOWN"
    assert normalize_lateral(2, 1, "left") == -normalize_lateral(2, 1, "right")
    intrinsics = {"fx": 100, "fy": 100, "cx": 50, "cy": 50}
    pixel = project_pinhole([1, 2, 10], intrinsics)
    assert pixel == [60, 70]
    assert viewing_ray(pixel, intrinsics) == [0.1, 0.2, 1.0]
    print("DSCM synthetic checks passed: single/two changes, timing order, overlap abstention, handedness, pinhole.")


if __name__ == "__main__":
    main()
