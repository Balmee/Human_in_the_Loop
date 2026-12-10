"""Join independently reviewed delivery labels without overwriting existing annotations."""
import argparse
from collections import Counter
from pathlib import Path

from audit import ROOT, write_csv
from video_validation import read_csv

FIRST_CONTACT = {"bat": "BAT_FIRST", "pad": "PAD_FIRST", "batpad": "BAT_FIRST"}
PRIOR_ORDER = {"BAT_ONLY": "BAT_FIRST", "PAD_ONLY": "PAD_FIRST",
               "BAT_THEN_PAD": "BAT_FIRST", "PAD_THEN_BAT": "PAD_FIRST"}


def import_review(source, tables):
    deliveries = read_csv(tables / "delivery_quality.csv")
    by_id = {row["delivery_id"]: row for row in deliveries}
    annotations = {row["delivery"]: row for row in read_csv(tables / "video_annotations.csv")}
    sensor = {row["delivery_id"]: row for row in read_csv(tables / "decisions.csv")}
    reviewed = {}
    for line_number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or fields[1] not in FIRST_CONTACT:
            raise ValueError(f"Invalid label record on line {line_number}")
        delivery_id, label = fields
        if delivery_id not in by_id or delivery_id in reviewed:
            raise ValueError(f"Unknown or duplicate delivery ID on line {line_number}: {delivery_id}")
        reviewed[delivery_id] = (label, line_number)

    rows = []
    for row in deliveries:
        key = row["delivery_id"]
        label, line = reviewed.get(key, ("", None))
        first = FIRST_CONTACT.get(label)
        previous = annotations.get(row["delivery"], {})
        prior = PRIOR_ORDER.get(previous.get("label")) if previous.get("visual_verified") == "true" else None
        predicted = sensor.get(key, {}).get("contact_class")
        comparison = ("excluded_no_reviewer_label" if first is None else
                      "sensor_result_unavailable" if predicted is None else
                      "abstained" if predicted == "UNCERTAIN" else
                      "agreed" if predicted == first else "disagreed")
        rows.append({"delivery": row["delivery"], "delivery_id": key,
                     "reviewer_label": label, "reviewer_first_contact": first,
                     "reviewer_sequence": "BAT_THEN_PAD" if label == "batpad" else "",
                     "review_source": source.name if first else "",
                     "source_line": line, "review_status": "reviewed" if first else "omitted",
                     "previous_visual_label": previous.get("label"),
                     "previous_verified_order": prior,
                     "reviewer_disagreement": bool(first and prior and first != prior),
                     "verified_sensor_contact_time_ms": None,
                     "sensor_contact_class": predicted, "comparison_status": comparison})
    write_csv(tables, "reviewer_contact_labels", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    result = import_review(args.source, ROOT / "outputs/tables")
    print("Reviewer labels:", dict(Counter(row["reviewer_label"] or "omitted" for row in result)))
    print("First contact:", dict(Counter(row["reviewer_first_contact"] or "omitted" for row in result)))
    print("Sensor comparisons:", dict(Counter(row["comparison_status"] for row in result)))
    print("Review disagreements:", [row["delivery"] for row in result if row["reviewer_disagreement"]])
