"""Compare reduced inputs and missing-input fallback on the original development folds."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import ROOT, write_csv
from compare_arc_contact_features import CALLS, categorize
from live_arc import contact_features, coordinates, number
from train_arc_contact import development_folds, evaluate_fold, load_training_rows


def reduced_features(record):
    speed = number(record, "speed_mph")
    point = coordinates(record, "contact_xyz_m", 3)
    if speed is None or speed <= 0 or point is None:
        return None
    bounce = number(record, "bounce_t_ms")
    contact = number(record, "contact_t_ms")
    if bounce is not None and contact is not None and contact < bounce:
        return None
    return [speed, *point]


def fit_reduced(rows):
    usable = [(vector, row["actual"] == "BAT_FIRST") for row in rows
              if (vector := reduced_features(row["record"])) is not None]
    if len({label for _, label in usable}) < 2:
        return None
    vectors, labels = zip(*usable, strict=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced"))
    return model.fit(vectors, labels)


def evaluate_development(rows):
    for protocol, fold, training, validation in development_folds(rows):
        reduced = fit_reduced(training)
        baseline = evaluate_fold(protocol, fold, training, validation)
        for row, frozen in zip(validation, baseline, strict=True):
            vector = reduced_features(row["record"])
            score = (float(reduced.predict_proba([vector])[0, 1])
                     if reduced is not None and vector is not None else None)
            reduced_call = ("" if reduced is None else
                            "UNCERTAIN" if score is None else categorize(score))
            route = contact_features(row["record"]) is None
            yield {**frozen, "full_input_missing_or_invalid": route,
                   "reduced_input_available": vector is not None,
                   "reduced_bat_first_score": score, "reduced_prediction": reduced_call,
                   "fallback_prediction": (reduced_call if route and reduced_call in CALLS
                                           and frozen["prediction"] == "UNCERTAIN" else frozen["prediction"])}


def summarize(records):
    for protocol in ("held_out_session", "within_session_ordered_blocks"):
        rows = [row for row in records if row["protocol"] == protocol]
        for key in ("prediction", "fallback_prediction", "reduced_prediction"):
            calls = [row for row in rows if row[key] in CALLS]
            correct = sum(row[key] == row["actual"] for row in calls)
            yield {"protocol": protocol, "model": key, "deliveries": len(rows),
                   "correct": correct, "incorrect": len(calls) - correct,
                   "abstained": sum(row[key] == "UNCERTAIN" for row in rows),
                   "unscorable": sum(not row[key] for row in rows),
                   "bat_called_pad": sum(row["actual"] == "BAT_FIRST" and row[key] == "PAD_FIRST"
                                         for row in calls)}


def main():
    tables = ROOT / "outputs/tables"
    records = list(evaluate_development(load_training_rows()))
    summary = list(summarize(records))
    write_csv(tables, "arc_reduced_input_comparison", records)
    write_csv(tables, "arc_reduced_input_summary", summary)
    for row in summary:
        print(row)
    for row in records:
        if row["full_input_missing_or_invalid"]:
            print("Missing-input validation:", row)


if __name__ == "__main__":
    main()
