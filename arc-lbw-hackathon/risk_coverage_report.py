"""Summarize grouped out-of-fold risk versus coverage for explicit error budgets."""
import argparse
import csv
import math
from pathlib import Path

from audit import ROOT
from video_validation import read_csv


def wilson_upper(errors, calls, z=1.96):
    if not calls:
        return None
    p = errors / calls
    denominator = 1 + z * z / calls
    centre = p + z * z / (2 * calls)
    radius = z * math.sqrt(p * (1 - p) / calls + z * z / (4 * calls * calls))
    return (centre + radius) / denominator


def summarize(rows, max_error_rate):
    output = []
    for protocol in ("held_out_session", "within_session_ordered_blocks"):
        group = [row for row in rows if row["protocol"] == protocol]
        scored = [row for row in group if row["fold_status"] == "scored"]
        scored_classes = {row["actual"] for row in scored}
        for threshold_pct in range(50, 96):
            threshold = threshold_pct / 100
            calls = []
            abstentions = 0
            for row in scored:
                score = float(row["bat_first_model_score"]) if row["bat_first_model_score"] else None
                prediction = ("BAT_FIRST" if score is not None and score >= threshold else
                              "PAD_FIRST" if score is not None and score <= 1 - threshold else None)
                if prediction is None:
                    abstentions += 1
                else:
                    calls.append((row["actual"], prediction))
            incorrect = sum(actual != prediction for actual, prediction in calls)
            error_rate = incorrect / len(calls) if calls else None
            upper = wilson_upper(incorrect, len(calls))
            both_classes_scored = scored_classes == {"BAT_FIRST", "PAD_FIRST"}
            output.append({"protocol": protocol, "threshold": threshold,
                           "deliveries": len(group), "scored": len(scored),
                           "unscorable": len(group) - len(scored), "calls": len(calls),
                           "correct": len(calls) - incorrect, "incorrect": incorrect,
                           "abstentions": abstentions,
                           "bat_first_scored": sum(row["actual"] == "BAT_FIRST" for row in scored),
                           "pad_first_scored": sum(row["actual"] == "PAD_FIRST" for row in scored),
                           "both_classes_scored": both_classes_scored,
                           "coverage_on_scorable": len(calls) / len(scored) if scored else None,
                           "selective_error_rate": error_rate,
                           "wilson_95_upper_error_rate": upper,
                           "bat_first_called_pad_first": sum(a == "BAT_FIRST" and p == "PAD_FIRST"
                                                              for a, p in calls),
                           "meets_requested_error_target": bool(
                               both_classes_scored and calls and upper <= max_error_rate),
                           "requested_error_target": max_error_rate})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-error-rate", type=float, required=True,
                        help="Maximum allowed wrong-call fraction among non-abstained cases")
    args = parser.parse_args()
    if not 0 < args.max_error_rate < 1:
        parser.error("--max-error-rate must be between 0 and 1")
    source = ROOT / "outputs/tables/arc_contact_training_checks.csv"
    rows = read_csv(source)
    report = summarize(rows, args.max_error_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    for protocol in ("held_out_session", "within_session_ordered_blocks"):
        feasible = [row for row in report if row["protocol"] == protocol and row["meets_requested_error_target"]]
        print(protocol, "thresholds meeting target:",
              [row["threshold"] for row in feasible] or "none")
    print("Wrote:", args.output)


if __name__ == "__main__":
    main()
