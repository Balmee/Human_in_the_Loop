"""Compare the current classifier with a quality-gated 75 ms turn-angle classifier."""
import json
import math
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import ROOT, write_csv
from compare_arc_contact_features import categorize
from compare_arc_trajectory import marker_fits
from live_arc import contact_features
from train_arc_contact import development_folds, evaluate_fold, load_training_rows


def angle_features(row, fits):
    base = contact_features(row["record"])
    fit = fits[row["delivery"]]
    angle = fit.get("direction_change_deg")
    if (base is not None and fit["trajectory_status"] == "supported_heuristic"
            and fit.get("fit_window_ms") == 75 and angle is not None and math.isfinite(angle)):
        return [*base, angle]


def main():
    rows = load_training_rows()
    fits = marker_fits(rows, json.loads((ROOT / "config.json").read_text()))
    comparisons = []
    for protocol, fold, training, validation in development_folds(rows):
        pairs = [(v, r["actual"] == "BAT_FIRST") for r in training
                 if (v := angle_features(r, fits)) is not None]
        models = {}
        if len({bat for _, bat in pairs}) == 2:
            vectors, labels = zip(*pairs)
            for name, width in [("angle", 8), ("matched", 7)]:
                models[name] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
                models[name].fit([v[:width] for v in vectors], labels)
        baseline = evaluate_fold(protocol, fold, training, validation)
        for r, result in zip(validation, baseline, strict=True):
            v = angle_features(r, fits)
            use_angle = bool(models) and v is not None
            result.update(angle_route=use_angle, angle_training_count=len(pairs))
            for name, width in [("angle", 8), ("matched", 7)]:
                score = (float(models[name].predict_proba([v[:width]])[0, 1])
                         if use_angle else result["bat_first_model_score"])
                result[name + "_score"] = score
                result[name + "_call"] = categorize(score) if use_angle else result["prediction"]
            comparisons.append(result)
    write_csv(ROOT / "outputs/tables", "arc_turn_angle_comparison", comparisons)
    for protocol in sorted({r["protocol"] for r in comparisons}):
        group = [r for r in comparisons if r["protocol"] == protocol]
        print(protocol, "angle route", sum(r["angle_route"] for r in group))
        for name in ("prediction", "matched_call", "angle_call"):
            print(name, Counter((r["actual"],r[name]) for r in group))

if __name__ == "__main__":
    main()
