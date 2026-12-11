"""Lock paired predictions, select on development sessions, and score held-out sessions."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sqlite3

from audit import ROOT
from contact_capture import SURFACES, capture_manifest, historical_manifest, save_json
from live_arc import evaluate
from risk_coverage_report import wilson_upper
from video_validation import read_csv


ASSESSABLE = SURFACES | {"SIMULTANEOUS", "NO_CONTACT"}
POLICIES = ("frozen", "clipping_candidates_only", "clipping_gated_frozen", "geometry_assisted")
THRESHOLDS = (.55, .65, .75, .85, .95)
CALL_ERROR_LIMIT = .10
BAT_AS_PAD_LIMIT = .05
BOUNCE_FLAGS = {"consistent_with_pitch_bounce", "consistent_with_later_turf_bounce"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def predict(record, model, capture):
    # Review labels are joined only at scoring time. This input is limited to
    # sensor payload, independently produced geometry, and capture provenance.
    sensor = {k: v for k, v in record.items() if k not in ("collision_geometry", "dscm_geometry_events")}
    ball = evaluate(sensor, model)
    acceleration = ball.get("acceleration_review", {"status": "acceleration_unavailable"})
    geometry = record.get("collision_geometry")
    order = "UNCERTAIN"
    geometry_status = "verified_geometry_unavailable"
    if (isinstance(geometry, dict) and geometry.get("delivery_id") == record["delivery_id"] and
            capture.get("calibration_id") and capture.get("sync_error_ms") is not None and
            capture.get("camera_a") and capture.get("camera_b") and capture["camera_a"] != capture["camera_b"]):
        uncertainty = geometry.get("uncertainty")
        bound = uncertainty.get("alignment_error_bound_ms") if isinstance(uncertainty, dict) else None
        if type(bound) in (int, float) and math.isfinite(bound) and bound >= capture["sync_error_ms"]:
            result = evaluate(dict(delivery_id=record["delivery_id"], collision_geometry=geometry))
            order = result["contact_class"]
            if "collision_geometry_unverified_or_uncertain" not in result["quality_flags"]:
                geometry_status = geometry["class"]
            else:
                geometry_status = "geometry_unverified_or_uncertain"
    candidates = [e for e in acceleration.get("clipping_aware_candidates", [])
                  if not BOUNCE_FLAGS.intersection(e["review_flags"])]
    gated = ball["contact_class"] if len(candidates) == 1 else "UNCERTAIN"
    return dict(score=ball["bat_first_model_score"], acceleration=acceleration,
                geometry_status=geometry_status, calls={"frozen": ball["contact_class"],
                    "clipping_candidates_only": "UNCERTAIN", "clipping_gated_frozen": gated,
                    "geometry_assisted": order})


def lock_predictions(manifest, feed, output):
    deliveries, digest = capture_manifest(manifest)
    history = historical_manifest()
    old_sessions = {r["session_id"] for r in history}
    old_ids = {r["delivery_id"] for r in history}
    if any(r["split"] == "holdout" and (r["session_id"] in old_sessions or key in old_ids)
           for key, r in deliveries.items()):
        raise ValueError("The supplied historical export is development data. Holdout sessions must be fresh.")
    file = ROOT / "outputs/arc_contact_model.json"
    model_bytes = file.read_bytes()
    model = json.loads(model_bytes)
    rows = {}
    with feed.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["delivery_id"]
            if key not in deliveries or key in rows:
                raise ValueError(f"{key}: unexpected or repeated feed delivery ID")
            rows[key] = predict(row, model, deliveries[key])
    save_json(output, dict(manifest_sha256=digest, model_sha256=hashlib.sha256(model_bytes).hexdigest(),
                           predictions=rows))


def classify(score, bat, pad):
    if score is None:
        return "UNCERTAIN"
    if score >= bat:
        return "BAT_FIRST"
    if score <= 1 - pad:
        return "PAD_FIRST"
    return "UNCERTAIN"


def decision(row, rule):
    if row is None:
        return "UNCERTAIN"
    if isinstance(rule, str):
        return row["calls"][rule]
    return classify(row["score"], rule["bat_threshold"], rule["pad_threshold"])


def metrics(ids, predictions, references, rule):
    counts = Counter()
    dangerous_ids = []
    for key in ids:
        label = references.get(key, {}).get("label", "UNAVAILABLE")
        if label not in ASSESSABLE:
            counts["unscorable"] += 1
            continue
        counts["bat_first"] += label == "BAT_FIRST"
        row = predictions.get(key)
        counts["missing_prediction"] += row is None
        call = decision(row, rule)
        counts["abstentions" if call == "UNCERTAIN" else "correct" if call == label else "wrong"] += 1
        if label == "BAT_FIRST" and call == "PAD_FIRST":
            dangerous_ids.append(key)
    assessable = len(ids) - counts["unscorable"]
    calls = counts["correct"] + counts["wrong"]
    summary = {key: counts[key] for key in ("correct", "wrong", "abstentions", "unscorable", "missing_prediction", "bat_first")}
    return dict(deliveries=len(ids), assessable=assessable, calls=calls, **summary,
                per_100_deliveries={key: 100 * counts[key] / len(ids) if ids else None
                                   for key in ("correct", "wrong", "abstentions", "unscorable")},
                wrong_among_calls=counts["wrong"] / calls if calls else None,
                wrong_among_calls_upper_95=wilson_upper(counts["wrong"], calls),
                bat_first_called_pad_ids=dangerous_ids,
                bat_first_called_pad_rate=len(dangerous_ids) / counts["bat_first"] if counts["bat_first"] else None,
                bat_first_called_pad_upper_95=wilson_upper(len(dangerous_ids), counts["bat_first"]))


def candidate_metrics(ids, predictions, references, detector):
    counts = Counter()
    for key in ids:
        ref = references.get(key, {})
        contacts = ref.get("contacts", [])
        if not contacts and ref.get("label") != "NO_CONTACT":
            continue
        evidence = predictions.get(key, {}).get("acceleration", {})
        counts["eligible_deliveries"] += 1
        counts["timed_reference_contacts"] += len(contacts)
        counts["no_contact_controls"] += ref.get("label") == "NO_CONTACT"
        close_pair = (len(contacts) == 2 and contacts[1]["interval_ms"][1] -
                      contacts[0]["interval_ms"][0] <= 25)
        counts["confirmed_close_pairs_at_most_25_ms"] += close_pair
        if detector not in evidence:
            counts["deliveries_missing_acceleration"] += 1
            continue
        candidates = [e for e in evidence[detector]
                      if not BOUNCE_FLAGS.intersection(e["review_flags"])]
        overlaps = []
        for lo, hi in (c["interval_ms"] for c in contacts):
            overlaps.append([i for i, event in enumerate(candidates) if event["rise_interval_ms"][0] is not None
                             and event["rise_interval_ms"][0] <= hi and lo <= event["rise_interval_ms"][1]])
        matched = [hits[0] for hits in overlaps if len(hits) == 1 and
                   sum(hits[0] in other for other in overlaps) == 1]
        counts["uniquely_matched_contacts"] += len(matched)
        counts["close_pairs_with_both_contacts_matched"] += (
            close_pair and len(matched) == 2 and
            candidates[matched[0]]["rise_interval_ms"][1] < candidates[matched[1]]["rise_interval_ms"][0])
        if ref.get("contact_count_resolved") or ref.get("label") == "NO_CONTACT":
            counts["unmatched_candidates"] += len(candidates) - len(matched)
        else:
            counts["deliveries_with_unresolved_contact_count"] += 1
        counts["negative_controls_with_candidates"] += ref.get("label") == "NO_CONTACT" and bool(candidates)
    return {key: counts[key] for key in ("eligible_deliveries", "timed_reference_contacts", "uniquely_matched_contacts",
                                         "unmatched_candidates", "deliveries_missing_acceleration", "no_contact_controls",
                                         "negative_controls_with_candidates", "deliveries_with_unresolved_contact_count",
                                         "confirmed_close_pairs_at_most_25_ms", "close_pairs_with_both_contacts_matched")}


def limits_pass(result):
    overall, bat = result["wrong_among_calls_upper_95"], result["bat_first_called_pad_upper_95"]
    return overall is not None and bat is not None and overall <= CALL_ERROR_LIMIT and bat <= BAT_AS_PAD_LIMIT


def class_sessions(ids, deliveries, references):
    return {label: sorted({deliveries[key]["session_id"] for key in ids
                           if references.get(key, {}).get("label") == label}) for label in sorted(SURFACES)}


def select_rule(deliveries, predictions, references):
    history = historical_manifest()
    old_sessions, old_ids = ({r[field] for r in history} for field in ("session_id", "delivery_id"))
    development = [k for k, row in deliveries.items() if row["split"] == "development"
                   and row["session_id"] not in old_sessions and k not in old_ids]
    sessions = class_sessions(development, deliveries, references)
    if any(len(values) < 2 for values in sessions.values()):
        return dict(status="independent_development_sessions_incomplete", rule=None, class_sessions=sessions)
    policies = [*POLICIES, *(dict(bat_threshold=a, pad_threshold=b) for a, b in product(THRESHOLDS, repeat=2))]
    dev_scores = [(rule, metrics(development, predictions, references, rule)) for rule in policies]
    passing = [(rule, result) for rule, result in dev_scores if limits_pass(result)]
    selected = max(passing, key=lambda pair: (pair[1]["correct"], -pair[1]["wrong"],
                   -len(pair[1]["bat_first_called_pad_ids"])), default=(None, None))
    return dict(status="selected_pending_holdout" if selected[0] is not None else "no_development_policy_meets_limits",
                rule=selected[0], development_result=selected[1], class_sessions=sessions,
                development_scores=[dict(rule=rule, **result) for rule, result in dev_scores])


def study_report(deliveries, predictions, references, selected=None, historical=False):
    development = [k for k, row in deliveries.items() if row["split"] == "development"]
    holdout = [k for k, row in deliveries.items() if row["split"] == "holdout"]
    dev_sessions = class_sessions(development, deliveries, references)
    holdout_sessions = class_sessions(holdout, deliveries, references)
    state = "historical_descriptive_only" if historical else "no_frozen_rule_selected"
    result = None
    if selected is not None:
        result = metrics(holdout, predictions, references, selected)
        if not all(len(values) >= 2 for values in holdout_sessions.values()):
            state = "independent_holdout_sessions_incomplete"
        else:
            state = "heldout_limits_met" if limits_pass(result) else "heldout_limits_not_met"
    scopes = {"development": development, "holdout": holdout}
    diagnostic_policies = {name: {rule: metrics(ids, predictions, references, rule) for rule in POLICIES}
                           for name, ids in scopes.items()}
    by_session = {}
    for session in sorted({row["session_id"] for row in deliveries.values()}):
        ids = [key for key, row in deliveries.items() if row["session_id"] == session]
        by_session[session] = {rule: metrics(ids, predictions, references, rule) for rule in POLICIES}
        if selected is not None and deliveries[ids[0]]["split"] == "holdout":
            by_session[session]["selected"] = metrics(ids, predictions, references, selected)
    return dict(status=state, error_limits=dict(wrong_among_calls=CALL_ERROR_LIMIT, bat_first_called_pad=BAT_AS_PAD_LIMIT),
                development_class_sessions=dev_sessions, holdout_class_sessions=holdout_sessions,
                selected_on_development=selected,
                selected_holdout_result=result,
                policies=diagnostic_policies,
                by_session=by_session,
                candidate_timing={name: {detector: candidate_metrics(ids, predictions, references, detector)
                    for detector in ("legacy_candidates", "clipping_aware_candidates")} for name, ids in scopes.items()})


def export_historical(output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"
    save_json(manifest, historical_manifest())
    deliveries, digest = capture_manifest(manifest)
    config = read_json(ROOT / "config.json")
    database = (ROOT / config["database"]).resolve(strict=True)
    snapshot = ROOT / "outputs/arc_ball_only_input.jsonl"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db, \
            (output / "feed.jsonl").open("x", encoding="utf-8") as destination:
        for line in snapshot.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            key = record["delivery_id"]
            if key not in deliveries:
                raise ValueError(f"{key}: replay input is outside the historical capture manifest")
            record["acceleration_samples"] = [dict(t_ms=t, axes=[x, y, z]) for t, x, y, z in db.execute("""
                SELECT s.t_ms, s.ax, s.ay, s.az FROM deliveries d
                JOIN samples c ON c.delivery=d.delivery AND c.idx=d.contact_index
                JOIN samples s ON s.delivery=d.delivery AND s.tag=c.tag
                WHERE d.delivery_id=? ORDER BY s.idx
            """, (key,)) if None not in (t, x, y, z)]
            record["turf_bounce_t_ms"] = [t for (t,) in db.execute("""
                SELECT s.t_ms FROM deliveries d, json_each(d.events) e
                JOIN samples s ON s.delivery=d.delivery AND s.idx=json_extract(e.value,'$.point')
                WHERE d.delivery_id=? AND json_extract(e.value,'$.type')='bounce_after'
            """, (key,))]
            destination.write(json.dumps(record, allow_nan=False) + "\n")
    refs = {row["delivery_id"]: dict(label=row["reviewer_first_contact"], contacts=[])
            for row in read_csv(ROOT / "outputs/tables/reviewer_contact_labels.csv")
            if row["reviewer_disagreement"].lower() != "true" and row["reviewer_first_contact"] in SURFACES}
    save_json(output / "archived_reviewer_labels.json", dict(manifest_sha256=digest, split="development",
                                                            source="archived_delivery_level", references=refs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict_cmd = commands.add_parser("predict")
    for name in ("manifest", "feed", "output"):
        predict_cmd.add_argument(name, type=Path)
    historical = commands.add_parser("historical")
    historical.add_argument("output", type=Path)
    select = commands.add_parser("select")
    score = commands.add_parser("score")
    for command in (select, score):
        for name in ("manifest", "predictions", "references", "output"):
            command.add_argument(name, type=Path)
    score.add_argument("--selection", type=Path)
    score.add_argument("--historical-descriptive", action="store_true")
    args = parser.parse_args()
    if args.command == "predict":
        lock_predictions(args.manifest, args.feed, args.output)
        return
    if args.command == "historical":
        export_historical(args.output)
        return
    deliveries, digest = capture_manifest(args.manifest)
    predictions, references = read_json(args.predictions), read_json(args.references)
    if predictions["manifest_sha256"] != digest or references["manifest_sha256"] != digest:
        raise ValueError("Predictions and references must share the same frozen capture manifest")
    if set(predictions["predictions"]) - deliveries.keys() or set(references["references"]) - deliveries.keys():
        raise ValueError("Input includes delivery IDs outside the capture manifest")
    split = references.get("split")
    if split not in {"development", "holdout"} or any(deliveries[k]["split"] != split for k in references["references"]):
        raise ValueError("Reference file must identify one split and contain reviews from that split only")
    prediction_hash = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    independently_reviewed = references.get("source") == "independent_timed_review"
    if args.command == "select":
        if split != "development" or not independently_reviewed:
            raise ValueError("Rule selection requires independently reviewed development captures")
        rule = select_rule(deliveries, predictions["predictions"], references["references"])
        save_json(args.output, dict(manifest_sha256=digest, predictions_sha256=prediction_hash, **rule))
        print(rule["status"])
        return
    if not independently_reviewed and not args.historical_descriptive:
        raise ValueError("Archived labels require --historical-descriptive")
    selected = None
    if args.selection:
        if split != "holdout" or not independently_reviewed or args.historical_descriptive:
            raise ValueError("A frozen selection can be scored only on independent holdout reviews")
        selection = read_json(args.selection)
        if selection["manifest_sha256"] != digest or selection["predictions_sha256"] != prediction_hash:
            raise ValueError("Selection must use the same capture manifest and locked predictions")
        selected = selection["rule"]
        valid_rules = [*POLICIES, *(dict(bat_threshold=a, pad_threshold=b)
                                    for a, b in product(THRESHOLDS, repeat=2))]
        if selected is not None and (selected not in valid_rules or selection["status"] != "selected_pending_holdout"):
            raise ValueError("The selection must contain a supported rule frozen for holdout scoring")
    report = study_report(deliveries, predictions["predictions"], references["references"],
                          selected=selected, historical=args.historical_descriptive)
    save_json(args.output, report)
    print(report["status"])


if __name__ == "__main__":
    main()
