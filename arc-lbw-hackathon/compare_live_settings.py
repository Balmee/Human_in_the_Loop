"""Freeze, run and score three paired Arc contact settings for the unseen live test."""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

from audit import ROOT
from compare_arc_reduced_input import fit_reduced, reduced_features
from live_arc import contact_features
from train_arc_contact import load_training_rows

SETTINGS = {"full_058": .58, "full_065": .65, "reduced_065": .65}
CLASSES = {"BAT_FIRST", "PAD_FIRST"}


def freeze():
    full = json.loads((ROOT / "outputs/arc_contact_model.json").read_text())
    scaler, classifier = fit_reduced(load_training_rows()).steps
    reduced = dict(mean=scaler[1].mean_.tolist(), scale=scaler[1].scale_.tolist(),
                   weights=classifier[1].coef_[0].tolist(), intercept=float(classifier[1].intercept_[0]))
    return {"models": {"full": full, "reduced": reduced}, "thresholds": SETTINGS}


def predict(record, bundle):
    key = record["delivery_id"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("delivery_id must be a non-empty string")
    vectors = {"full": contact_features(record), "reduced": reduced_features(record)}
    scores = {}
    for name, vector in vectors.items():
        model = bundle["models"][name]
        score = None
        if vector is not None:
            logit = model["intercept"] + sum((v - m) / s * w for v, m, s, w in
                                            zip(vector, model["mean"], model["scale"], model["weights"], strict=True))
            score = 1 / (1 + math.exp(-max(-700, min(700, logit))))
        scores[name] = score
    calls = {}
    for name, threshold in bundle["thresholds"].items():
        score = scores[name.split("_")[0]]
        if score is None:
            calls[name] = "UNCERTAIN"
        elif score >= threshold:
            calls[name] = "BAT_FIRST"
        elif score <= 1 - threshold:
            calls[name] = "PAD_FIRST"
        else:
            calls[name] = "UNCERTAIN"
    return dict(delivery_id=key, scores=scores, calls=calls)


def report(predictions, labels):
    counts = {setting: Counter() for setting in SETTINGS}
    errors = {setting: [] for setting in SETTINGS}
    paired = 0
    bat = 0
    for key, row in predictions.items():
        actual = labels.get(key)
        if actual not in CLASSES:
            continue
        paired += 1
        bat += actual == "BAT_FIRST"
        for setting, count in counts.items():
            call = row["calls"][setting]
            count["uncertain" if call == "UNCERTAIN" else "correct" if call == actual else "wrong"] += 1
            if actual == "BAT_FIRST" and call == "PAD_FIRST":
                errors[setting].append(key)
    settings = {}
    for name, count in counts.items():
        n = len(errors[name])
        settings[name] = dict(correct=count["correct"], wrong=count["wrong"], uncertain=count["uncertain"],
                              bat_first_called_pad=n, bat_first_called_pad_rate=n / bat if bat else None,
                              bat_first_called_pad_ids=errors[name])
    return dict(paired=paired, reviewer_bat_first=bat, reviewer_pad_first=paired-bat,
                predictions_without_usable_label=len(predictions)-paired,
                labels_without_prediction=len({k for k,v in labels.items() if v in CLASSES}-predictions.keys()),
                settings=settings)


def unique_rows(rows, convert):
    result = {}
    for row in rows:
        key = row["delivery_id"]
        if key in result:
            raise ValueError(f"Duplicate delivery_id: {key}")
        result[key] = convert(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_cmd = commands.add_parser("freeze")
    freeze_cmd.add_argument("bundle", type=Path)
    run = commands.add_parser("predict")
    run.add_argument("bundle", type=Path)
    run.add_argument("--input", type=Path, help="Normalized Arc JSONL. Defaults to stdin.")
    run.add_argument("--output", required=True, type=Path, help="New JSONL file for locked predictions.")
    score = commands.add_parser("score")
    score.add_argument("predictions", type=Path)
    score.add_argument("labels", type=Path, help="CSV with delivery_id and reviewer_first_contact.")
    args = parser.parse_args()
    if args.command == "freeze":
        with args.bundle.open("x", encoding="utf-8") as f:
            json.dump(freeze(), f, indent=2)
    elif args.command == "predict":
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        source = args.input.open(encoding="utf-8-sig") if args.input else sys.stdin
        seen = set()
        try:
            with args.output.open("x", encoding="utf-8") as f:
                for line in source:
                    if not line.strip():
                        continue
                    row = predict(json.loads(line), bundle)
                    key = row["delivery_id"]
                    if key in seen:
                        raise ValueError(f"Duplicate delivery_id: {key}")
                    seen.add(key)
                    print(json.dumps(row), file=f, flush=True)
        finally:
            if args.input:
                source.close()
    else:
        with args.predictions.open(encoding="utf-8-sig") as f:
            predictions = unique_rows((json.loads(line) for line in f if line.strip()), lambda r: r)
        with args.labels.open(encoding="utf-8-sig", newline="") as f:
            labels = unique_rows(csv.DictReader(f), lambda r: "" if r.get("reviewer_disagreement", "").strip().lower() == "true"
                                 else r["reviewer_first_contact"].strip().upper())
        print(json.dumps(report(predictions, labels), indent=2))


if __name__ == "__main__":
    main()
