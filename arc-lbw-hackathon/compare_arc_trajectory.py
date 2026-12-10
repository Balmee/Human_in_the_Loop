"""Evaluate Arc marker-anchored trajectory features with no acceleration inputs."""
import json
import math
import sqlite3
from contextlib import closing

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import ROOT, write_csv
from compare_arc_contact_features import CALLS, categorize
from live_arc import contact_features
from prototype import contiguous, trajectory
from train_arc_contact import development_folds, evaluate_fold, load_training_rows


def marker_fits(rows, config):
    path = (ROOT / config["database"]).resolve(strict=True)
    result = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for row in rows:
            delivery = row["delivery"]
            markers = db.execute("""
                SELECT s.tag, s.t_ms FROM deliveries d JOIN samples s
                ON s.delivery = d.delivery AND s.idx = d.contact_index WHERE d.delivery = ?
            """, (delivery,)).fetchall()
            if len(markers) != 1:
                result[delivery] = {"trajectory_status": "contact_marker_unresolved"}
                continue
            tag, marker = markers[0]
            width = max(config["fit_widths_ms"])
            samples = db.execute("""
                SELECT t_ms, x, y, z FROM samples
                WHERE delivery = ? AND tag IS ? AND t_ms BETWEEN ? AND ?
                  AND is_valid_location = 1 AND x IS NOT NULL AND y IS NOT NULL AND z IS NOT NULL
                ORDER BY t_ms, idx
            """, (delivery, tag, marker - width, marker + width)).fetchall()
            positions = {}
            for time, *xyz in samples:
                if all(math.isfinite(value) for value in xyz):
                    positions.setdefault(time, xyz)
            # Include the marker as a segment anchor, even if its own position failed validation.
            positions.setdefault(marker, [np.nan] * 3)
            clock = np.array(sorted(positions))
            marker_position = int(np.searchsorted(clock, marker))
            section = next(segment for segment in contiguous(clock, config["gap_ms"])
                           if segment[0] <= marker_position <= segment[-1])
            xyz = np.array([positions[time] for time in clock[section]])
            fits, status = trajectory(clock[section] - marker, xyz, np.isfinite(xyz).all(axis=1),
                                      config["fit_widths_ms"], config["fit_guard_ms"],
                                      config["fit_minimum_points"], config["position_error_m"])
            result[delivery] = {"trajectory_status": status, "arc_contact_marker_t_ms": marker,
                                "fit_windows_available": len(fits), **(fits[-1][0] if fits else {})}
    return result


def model_vector(row, fits, augmented):
    base = contact_features(row["record"])
    fit = fits[row["delivery"]]
    change = [fit.get("speed_change_m_s"), fit.get("direction_change_deg")]
    if (base is None or fit["trajectory_status"] != "supported_heuristic" or
            not all(value is not None and math.isfinite(value) for value in change)):
        return None
    return [*base, *change] if augmented else base


def fit_subset(rows, fits, augmented):
    vectors = [(model_vector(row, fits, augmented), row["actual"] == "BAT_FIRST") for row in rows]
    available = [(vector, bat) for vector, bat in vectors if vector is not None]
    if len({bat for _, bat in available}) != 2:
        return None, len(available)
    x, y = zip(*available)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced"))
    return model.fit(x, y), len(available)


def prediction(model, vector):
    if model is None:
        return ""
    if vector is None:
        return "UNCERTAIN"
    return categorize(float(model.predict_proba([vector])[0, 1]))


def summarize(pairs):
    for protocol in ("held_out_session", "within_session_ordered_blocks"):
        rows = [row for row in pairs if row["protocol"] == protocol]
        for scope, scope_rows in (("all", rows), ("trajectory_eligible",
                                    [row for row in rows if row["trajectory_eligible"]])):
            for key in ("prediction", "matched_summary_prediction", "trajectory_prediction"):
                calls = [row for row in scope_rows if row[key] in CALLS]
                correct = sum(row[key] == row["actual"] for row in calls)
                yield {"protocol": protocol, "scope": scope, "model": key, "total": len(scope_rows),
                       "correct": correct, "incorrect": len(calls) - correct,
                       "abstained": sum(row[key] == "UNCERTAIN" for row in scope_rows),
                       "unscorable": sum(not row[key] for row in scope_rows),
                       "bat_called_pad": sum(row["actual"] == "BAT_FIRST" and row[key] == "PAD_FIRST"
                                             for row in calls),
                       "pad_called_bat": sum(row["actual"] == "PAD_FIRST" and row[key] == "BAT_FIRST"
                                             for row in calls)}


def main():
    tables = ROOT / "outputs/tables"
    rows = load_training_rows()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    fits = marker_fits(rows, config)
    write_csv(tables, "arc_contact_marker_trajectory_fits",
              ({"delivery": row["delivery"], "confirmed_first_contact": row["actual"],
                **fits[row["delivery"]]} for row in rows))
    pairs = []
    for protocol, fold, training, validation in development_folds(rows):
        summary, fit_count = fit_subset(training, fits, False)
        augmented, _ = fit_subset(training, fits, True)
        for row, original in zip(validation, evaluate_fold(protocol, fold, training, validation), strict=True):
            vector = model_vector(row, fits, True)
            pairs.append({**original, "trajectory_eligible": vector is not None,
                          "trajectory_training_deliveries": fit_count,
                          "trajectory_status": fits[row["delivery"]]["trajectory_status"],
                          "matched_summary_prediction": prediction(summary, vector[:-2] if vector else None),
                          "trajectory_prediction": prediction(augmented, vector)})
    write_csv(tables, "arc_trajectory_only_comparison", pairs)
    summary = list(summarize(pairs))
    write_csv(tables, "arc_trajectory_only_comparison_summary", summary)
    print("Supported trajectory fits:", sum(r["trajectory_status"] == "supported_heuristic" for r in fits.values()))
    print("Eligible with summary inputs:", sum(model_vector(row, fits, True) is not None for row in rows))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
