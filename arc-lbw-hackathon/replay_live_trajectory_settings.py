"""Run the frozen live comparison on replay records enriched from the Arc database."""
import json
import math
import sqlite3
from contextlib import closing

from audit import ROOT, write_csv
from compare_live_settings import GATED, PEAK_GATED, PEAK_RADIUS_MS, predict, report
from compare_arc_reduced_input import fit_reduced
from live_arc import contact_features
from train_arc_contact import development_folds, fit, load_training_rows
from video_validation import read_csv


def main():
    output = ROOT / "outputs"
    tables = output / "tables"
    bundle = json.loads((output / "live_comparison_models.json").read_text())
    config = json.loads((ROOT / "config.json").read_text())
    width = max(bundle["trajectory_gate"]["fit_widths_ms"]) + PEAK_RADIUS_MS
    database = (ROOT / config["database"]).resolve()
    labels = {r["delivery_id"]: r for r in read_csv(tables / "reviewer_contact_labels.csv")}
    identity = {r["delivery_id"]: int(r["delivery"]) for r in read_csv(tables / "delivery_quality.csv")}
    records = (output / "arc_ball_only_input.jsonl").read_text().splitlines()
    predictions = {}
    switches = []
    peaks = {}
    for row in read_csv(tables / "event_features.csv"):
        peaks.setdefault((int(row["delivery"]), row["tag"]), []).append(float(row["event_time_ms"]))
    enriched = {}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        for record in map(json.loads, records):
            key = record["delivery_id"]
            delivery = identity[key]
            markers = db.execute("""
                SELECT s.tag, s.t_ms FROM deliveries d JOIN samples s
                ON s.delivery = d.delivery AND s.idx = d.contact_index
                WHERE d.delivery = ?
            """, (delivery,)).fetchall()
            samples = []
            record["contact_acceleration_peaks_ms"] = []
            if len(markers) == 1:
                tag, time = markers[0]
                record["contact_acceleration_peaks_ms"] = [
                    peak for peak in peaks.get((delivery, tag), []) if abs(peak-time) <= PEAK_RADIUS_MS]
                if record["contact_t_ms"] != time:
                    raise ValueError(f"Replay and raw contact timestamps disagree on delivery {delivery}")
                for t,x,y,z in db.execute("""
                    SELECT t_ms,x,y,z FROM samples WHERE delivery = ? AND tag IS ?
                    AND t_ms BETWEEN ? AND ? AND is_valid_location = 1
                    ORDER BY t_ms, idx
                """, (delivery, tag, time-width, time+width)):
                    if all(value is not None and math.isfinite(value) for value in (x,y,z)):
                        samples.append({"t_ms":t, "xyz_m":[x,y,z], "is_valid_location":True})
            record["contact_trajectory_samples"] = samples
            prediction = predict(record, bundle)
            enriched[delivery] = record
            predictions[key] = prediction
            calls = prediction["calls"]
            if calls["full_058"] == "PAD_FIRST" and calls["full_065"] == "UNCERTAIN":
                label = labels.get(key, {})
                switches.append(dict(delivery=delivery, delivery_id=key,
                                     reviewer_label=label.get("reviewer_first_contact", ""),
                                     raw_valid_samples=len(samples),
                                     unique_sample_times=len({s["t_ms"] for s in samples}),
                                     gate_status=prediction["trajectory_gate_status"],
                                     blocked=calls[GATED] == "UNCERTAIN",
                                     peak_status=prediction["peak_trajectory_status"],
                                     peak_offset_ms=prediction["peak_offset_ms"],
                                     recovered=calls[GATED] == "UNCERTAIN" and calls[PEAK_GATED] == "PAD_FIRST",
                                     full_score=prediction["scores"]["full"], **calls))
    with (output / "historical_trajectory_paired_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions.values():
            print(json.dumps(row), file=f)
    write_csv(tables, "historical_058_trajectory_gate_switches", switches)
    summary = report(predictions, {k:r["reviewer_first_contact"] for k,r in labels.items()
                                   if r["reviewer_disagreement"].lower() != "true"})
    (output / "historical_trajectory_comparison.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))
    for row in switches:
        print(row)
    evaluate_heldout(enriched, bundle, tables)


def evaluate_heldout(enriched, bundle, tables):
    heldout = []
    summaries = {}
    for protocol, fold, train, validation in development_folds(load_training_rows()):
        usable = [r for r in train if contact_features(r["record"]) is not None]
        full = fit(usable) if len({r["actual"] for r in usable}) == 2 else None
        reduced_pipeline = fit_reduced(train)
        fold_bundle = None
        if full is not None and reduced_pipeline is not None:
            scaler, classifier = (step for _, step in reduced_pipeline.steps)
            reduced = dict(mean=scaler.mean_, scale=scaler.scale_, weights=classifier.coef_[0],
                           intercept=classifier.intercept_[0])
            fold_bundle = {**bundle, "models": {"full": full, "reduced": reduced}}
        predictions, labels = summaries.setdefault(protocol, ({}, {}))
        for row in validation:
            delivery = row["delivery"]
            key = str(delivery)
            prediction = (predict(enriched[delivery], fold_bundle) if fold_bundle else
                          dict(calls={}, scores={"full": None, "reduced": None},
                               trajectory_gate_status="unscorable_fold",
                               peak_trajectory_status="unscorable_fold", peak_offset_ms=None))
            predictions[key] = prediction
            labels[key] = row["actual"]
            heldout.append(dict(protocol=protocol, fold=fold, delivery=delivery, actual=row["actual"],
                                score=prediction["scores"]["full"],
                                reduced_score=prediction["scores"]["reduced"],
                                marker_status=prediction["trajectory_gate_status"],
                                peak_status=prediction["peak_trajectory_status"],
                                peak_offset_ms=prediction["peak_offset_ms"],
                                **{k:prediction["calls"].get(k) for k in
                                   ("full_058", "full_065", "reduced_065", GATED, PEAK_GATED)}))
    write_csv(tables, "five_settings_heldout", heldout)
    switches = [r for r in heldout if r["full_058"] == "PAD_FIRST"
                and r["full_065"] == "UNCERTAIN"]
    write_csv(tables, "peak_gate_heldout_switches", switches)
    results = {protocol: report(*pair) for protocol, pair in summaries.items()}
    (tables.parent / "five_settings_heldout_summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
