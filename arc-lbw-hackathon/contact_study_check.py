"""Check separation of candidate timing, verified surfaces, and held-out selection."""

from clipping_acceleration import match_verified_contacts
from collision_geometry import evaluate
from collision_geometry_check import case
from contact_capture import adjudicate
from contact_study import POLICIES, candidate_metrics, predict, select_rule, study_report
from live_arc import evaluate as live_evaluate


def main():
    capture = dict(camera_a="a.mp4", camera_b="b.mp4", sync_error_ms=.25,
                   calibration_id="calibration", split="development")
    bat = dict(label="BAT_FIRST", first=[100, 101], second=[116, 117], second_surface="PAD")
    deliveries = {"synthetic": capture}
    a, b = {key: {**bat, "reviewer_id": key} for key in ("reader-a", "reader-b")}.values()
    reference = adjudicate(deliveries, {"synthetic": a}, {"synthetic": b})["synthetic"]
    assert reference["label"] == "BAT_FIRST" and reference["contact_count_resolved"]
    overlap = {**b, "first": [100, 116], "second": [116.1, 117]}
    assert adjudicate(deliveries, {"synthetic": a}, {"synthetic": overlap})["synthetic"]["label"] == "AMBIGUOUS"
    off_clock = {**b, "first": [90, 91]}
    assert adjudicate(deliveries, {"synthetic": a}, {"synthetic": off_clock})["synthetic"]["label"] == "AMBIGUOUS"
    concealed = {**b, "second": None, "second_surface": "", "second_unresolved": True}
    unresolved = adjudicate(deliveries, {"synthetic": a}, {"synthetic": concealed})["synthetic"]
    assert unresolved["label"] == "BAT_FIRST" and not unresolved["contact_count_resolved"]

    samples = [dict(t_ms=float(t), axes=[.2, 0, 0]) for t in range(40, 170)]
    for t in (100, 101, 116, 117):
        samples[t - 40]["axes"][0] = 2.0
    record = dict(delivery_id="synthetic", contact_t_ms=103, acceleration_samples=samples)
    evidence = live_evaluate(record)["acceleration_review"]
    candidates = evidence["clipping_aware_candidates"]
    assert len(evidence["legacy_candidates"]) == 1 and len(candidates) == 2
    assert [e["rise_interval_ms"] for e in candidates] == [[99., 100.], [115., 116.]]
    assert all(e["clipped"] and e["surface"] == "UNRESOLVED" for e in candidates)
    assert candidates[1]["review_flags"] == ["possible_continuation_of_earlier_rise"]
    assert evidence["verified_contact_count"] == 0
    timed = [dict(contact=c["surface"], time_ms=sum(c["interval_ms"]) / 2, time_error_ms=.75,
                  verified=True, shared_clock_verified=True) for c in reference["contacts"]]
    assert len(match_verified_contacts(candidates, timed)) == 2
    assert match_verified_contacts(candidates, [{**t, "time_error_ms": 10} for t in timed]) == []
    verified = live_evaluate({**record, "dscm_geometry_events": timed})["acceleration_review"]
    assert verified["verified_contact_count"] == 2

    geometry = evaluate(case(.6, 1.5))
    info = predict({**record, "collision_geometry": geometry, "dscm_geometry_events": timed}, None, capture)
    assert info["calls"]["geometry_assisted"] == "BAT_FIRST"
    assert info["acceleration"]["verified_contact_count"] == 0
    assert predict({**record, "collision_geometry": geometry}, None,
                   {**capture, "sync_error_ms": 2})["calls"]["geometry_assisted"] == "UNCERTAIN"
    for detector, pairs in (("legacy_candidates", 0), ("clipping_aware_candidates", 1)):
        timing = candidate_metrics(["synthetic"], {"synthetic": info}, {"synthetic": reference}, detector)
        assert timing["close_pairs_with_both_contacts_matched"] == pairs

    cases, predictions, references = {}, {}, {}
    for split in ("development", "holdout"):
        for session in range(2):
            session_id = f"synthetic-{split}-{session}"
            for n in range(60):
                key = f"{session_id}-{n}"
                truth = "BAT_FIRST" if n < 40 else "PAD_FIRST"
                cases[key] = dict(split=split, session_id=session_id)
                references[key] = dict(label=truth)
                calls = {rule: "UNCERTAIN" for rule in POLICIES}
                calls["frozen"] = "PAD_FIRST"
                predictions[key] = dict(calls=calls, score=.91 if truth == "BAT_FIRST" else .28)
    selected = select_rule(cases, predictions, references)
    assert selected["status"] == "selected_pending_holdout"
    assert selected["rule"] == {"bat_threshold": .55, "pad_threshold": .55}
    result = study_report(cases, predictions, references, selected["rule"])
    assert result["status"] == "heldout_limits_met" and result["selected_holdout_result"]["correct"] == 120
    for key in cases:
        if cases[key]["split"] == "holdout" and references[key]["label"] == "BAT_FIRST":
            predictions[key]["score"] = .05
    regression = study_report(cases, predictions, references, selected["rule"])
    assert regression["status"] == "heldout_limits_not_met"
    assert regression["selected_holdout_result"]["bat_first_called_pad_rate"] == 1
    print("PASS: first-rise evidence, blind timing, geometry gates, and held-out risk limits")


if __name__ == "__main__":
    main()
