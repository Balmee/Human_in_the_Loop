"""Synthetic timing agreement and abstention checks."""
from directional_sequential_collision import corroborate_events

events = [dict(time_ms=t, time_uncertainty_ms=2, supported_above_position_error=True)
          for t in (10, 50)]
for first, second in [("BAT", "PAD"), ("PAD", "BAT")]:
    contacts = [dict(time_ms=t, time_error_ms=1, contact=obj, verified=True,
                     shared_clock_verified=True) for t, obj in [(11, first), (49, second)]]
    assert corroborate_events(events, contacts) == first + "_FIRST"
    assert corroborate_events(events[:1], contacts) == "UNKNOWN"
    assert corroborate_events([], contacts) == "UNKNOWN"
    for change in [dict(time_ms=12), dict(time_ms=70), dict(shared_clock_verified=False)]:
        assert corroborate_events(events, [contacts[0], contacts[1] | change]) == "UNKNOWN"
print("PASS: both orders, missing events, overlap, timing mismatch and unverified clock")
