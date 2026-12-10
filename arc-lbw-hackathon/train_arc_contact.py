"""Fit and audit a small ball-only model on the confirmed development labels."""
import json
from collections import Counter
from itertools import groupby

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit import ROOT, write_csv
from live_arc import contact_features, evaluate
from video_validation import read_csv

THRESHOLD = 0.65


def fit(rows):
    x = [contact_features(row["record"]) for row in rows]
    y = [row["actual"] == "BAT_FIRST" for row in rows]
    scaler = StandardScaler().fit(x)
    fitted = LogisticRegression(C=1.0, class_weight="balanced").fit(scaler.transform(x), y)
    return {"version": "arc-summary-logistic-v1", "features":
            ["speed_mph", "bounce_to_tracked_contact_ms", "pitched_x_m", "pitched_z_m",
             "contact_x_m", "contact_y_m", "contact_z_m"],
            "score_threshold": THRESHOLD, "score_calibrated": False,
            "calibration_status": "insufficient_independent_mixed_sessions",
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "weights": fitted.coef_[0].tolist(),
            "intercept": float(fitted.intercept_[0])}


def evaluate_fold(name, fold, training, validation):
    fit_rows = [row for row in training if contact_features(row["record"]) is not None]
    model = fit(fit_rows) if len({row["actual"] for row in fit_rows}) == 2 else None
    for row in validation:
        result = evaluate(row["record"], model) if model else None
        yield {"protocol": name, "fold": fold, "delivery": row["delivery"],
               "session_id": row["session_id"], "actual": row["actual"],
               "prediction": result["contact_class"] if result else "",
               "bat_first_model_score": result["bat_first_model_score"] if result else None,
               "fold_status": "scored" if result else "training_fold_has_one_class",
               "training_deliveries": len(fit_rows)}


def load_training_rows():
    output = ROOT / "outputs"
    tables = output / "tables"
    data = {row["delivery_id"]: row for row in read_csv(tables / "delivery_quality.csv")}
    records = {}
    for line in (output / "arc_ball_only_input.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[record["delivery_id"]] = record
    rows = []
    for row in read_csv(tables / "reviewer_contact_labels.csv"):
        if (row["delivery"] == "40" or row["reviewer_disagreement"] == "True" or
                row["reviewer_first_contact"] not in {"BAT_FIRST", "PAD_FIRST"}):
            continue
        key = row["delivery_id"]
        rows.append({"delivery": int(row["delivery"]), "actual": row["reviewer_first_contact"],
                     "session_id": data[key]["session_id"], "record": records[key]})
    rows.sort(key=lambda row: row["delivery"])
    return rows


def development_folds(rows):
    groups = {key: list(group) for key, group in groupby(
        sorted(rows, key=lambda row: row["session_id"]), key=lambda row: row["session_id"])}
    for key, validation in groups.items():
        training = [row for row in rows if row["session_id"] != key]
        yield "held_out_session", key, training, validation
    mixed = [group for group in groups.values() if len({row["actual"] for row in group}) == 2]
    for group in mixed:
        for fold, indices in enumerate(np.array_split(np.arange(len(group)), 3), 1):
            held_out = set(indices.tolist())
            yield ("within_session_ordered_blocks", fold,
                   [row for i, row in enumerate(group) if i not in held_out],
                   [row for i, row in enumerate(group) if i in held_out])


def main():
    output = ROOT / "outputs"
    tables = output / "tables"
    rows = load_training_rows()
    checks = [result for fold in development_folds(rows) for result in evaluate_fold(*fold)]
    write_csv(tables, "arc_contact_training_checks", checks)
    fit_rows = [row for row in rows if contact_features(row["record"]) is not None]
    model = fit(fit_rows)
    model["training_deliveries"] = [row["delivery"] for row in fit_rows]
    (output / "arc_contact_model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print("Confirmed labels:", dict(Counter(row["actual"] for row in rows)))
    print("Used to fit:", dict(Counter(row["actual"] for row in fit_rows)))
    for protocol in ("held_out_session", "within_session_ordered_blocks"):
        subset = [row for row in checks if row["protocol"] == protocol]
        print(protocol, dict(Counter((row["actual"], row["prediction"] or "UNSCORABLE") for row in subset)))


if __name__ == "__main__":
    main()
