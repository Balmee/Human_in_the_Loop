"""Paired development comparison of summary and contact-window feature models."""
from collections import Counter

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import ROOT, write_csv
from live_arc import contact_features
from train_arc_contact import THRESHOLD, development_folds, evaluate_fold, load_training_rows
from video_validation import read_csv

FEATURES = ("accel_peak", "speed_change_m_s", "direction_change_deg")
CALLS = {"BAT_FIRST", "PAD_FIRST"}


def closest_windows(tables):
    closest = {}
    for row in read_csv(tables / "event_features.csv"):
        if not row["contact_offset_ms"]:
            continue
        delivery = int(row["delivery"])
        distance = abs(float(row["contact_offset_ms"]))
        if distance <= 50 and (delivery not in closest or distance < closest[delivery][0]):
            closest[delivery] = (distance, row)
    return {delivery: row for delivery, (_, row) in closest.items()}


def augmented_vector(row, windows):
    base = contact_features(row["record"])
    if base is None:
        return None
    event = windows.get(row["delivery"], {})
    values = [float(event[key]) if event.get(key) else np.nan for key in FEATURES]
    return [*base, *values, float(event.get("clipping_flag") == "True"),
            float(event.get("trajectory_status") == "supported_heuristic")]


def categorize(score):
    if score >= THRESHOLD:
        return "BAT_FIRST"
    if score <= 1 - THRESHOLD:
        return "PAD_FIRST"
    return "UNCERTAIN"


def main():
    tables = ROOT / "outputs/tables"
    rows = load_training_rows()
    windows = closest_windows(tables)
    pairs = []
    for protocol, fold, training, validation in development_folds(rows):
        usable = [row for row in training if contact_features(row["record"]) is not None]
        enhanced = None
        if len({row["actual"] for row in usable}) == 2:
            enhanced = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced"))
            enhanced.fit([augmented_vector(row, windows) for row in usable],
                         [row["actual"] == "BAT_FIRST" for row in usable])
        for row, baseline in zip(validation, evaluate_fold(protocol, fold, training, validation), strict=True):
            vector = augmented_vector(row, windows)
            score = (float(enhanced.predict_proba([vector])[0, 1])
                     if enhanced is not None and vector is not None else None)
            predicted = ("" if enhanced is None else "UNCERTAIN" if score is None else categorize(score))
            event = windows.get(row["delivery"], {})
            pairs.append({**baseline, "augmented_prediction": predicted,
                          "augmented_bat_first_score": score,
                          "window_event_id": event.get("event_id"),
                          "window_offset_ms": event.get("contact_offset_ms"),
                          **{key: event.get(key) for key in FEATURES},
                          "clipping_flag": event.get("clipping_flag"),
                          "trajectory_status": event.get("trajectory_status")})
    write_csv(tables, "arc_contact_feature_comparison", pairs)
    summaries = []
    for protocol in ("held_out_session", "within_session_ordered_blocks"):
        subset = [row for row in pairs if row["protocol"] == protocol]
        for model, key in (("summary", "prediction"), ("summary_plus_contact_window", "augmented_prediction")):
            calls = [row for row in subset if row[key] in CALLS]
            correct = sum(row[key] == row["actual"] for row in calls)
            scored = sum(bool(row[key]) for row in subset)
            summaries.append({"protocol": protocol, "model": model,
                              "total": len(subset), "unscorable": len(subset) - scored,
                              "calls": len(calls), "correct": correct, "incorrect": len(calls) - correct,
                              "abstentions": scored - len(calls),
                              "coverage_on_scorable": len(calls) / scored if scored else None,
                              "accuracy_when_called": correct / len(calls) if calls else None,
                              "bat_called_pad": sum(row["actual"] == "BAT_FIRST" and row[key] == "PAD_FIRST"
                                                    for row in calls),
                              "pad_called_bat": sum(row["actual"] == "PAD_FIRST" and row[key] == "BAT_FIRST"
                                                    for row in calls)})
    write_csv(tables, "arc_contact_feature_comparison_summary", summaries)
    for row in summaries:
        print(row)
    selected = [windows.get(row["delivery"], {}) for row in rows]
    print("Feature availability:", dict(Counter(key for event in selected for key in FEATURES if event.get(key))))
    print("Clipped selected windows:", sum(event.get("clipping_flag") == "True" for event in selected))
    print("Supported trajectory fits:", sum(event.get("trajectory_status") == "supported_heuristic" for event in selected))


if __name__ == "__main__":
    main()
