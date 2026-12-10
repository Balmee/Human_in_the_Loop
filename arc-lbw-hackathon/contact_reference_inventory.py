"""Audit reviewer and video references without merging their provenance."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from audit import ROOT
from video_validation import read_csv, verified_annotation


FIRST = {"PAD_ONLY": "PAD_FIRST", "PAD_THEN_BAT": "PAD_FIRST",
         "BAT_ONLY": "BAT_FIRST", "BAT_THEN_PAD": "BAT_FIRST"}


def inventory(tables):
    quality = {row["delivery"]: row for row in read_csv(tables / "delivery_quality.csv")}
    reviews = {row["delivery"]: row for row in read_csv(tables / "reviewer_contact_labels.csv")}
    videos = {row["delivery"]: row for row in read_csv(tables / "video_annotations.csv")}
    rows = []
    for delivery in sorted(quality, key=int):
        q, r, v = quality[delivery], reviews.get(delivery, {}), videos.get(delivery, {})
        review_label = r.get("reviewer_first_contact") or ""
        video_label = FIRST.get(v.get("label", ""), "") if v.get("visual_verified") == "true" else ""
        disagreement = bool(review_label and video_label and review_label != video_label)
        complete_video_provenance = all(v.get(k) for k in
                                        ("label_source", "annotator", "label_confidence", "camera",
                                         "frame_start", "frame_end"))
        timed_video_reference = (bool(video_label) and complete_video_provenance and
                                 v.get("alignment_verified", "").lower() == "true" and
                                 bool(v.get("first_contact_ms")) and not disagreement and
                                 verified_annotation(v))
        if disagreement:
            status = "CONFLICT_REQUIRES_ADJUDICATION"
        elif timed_video_reference:
            status = "TIMED_VIDEO_REFERENCE"
        elif video_label and complete_video_provenance:
            status = "DELIVERY_LEVEL_VIDEO_ONLY"
        elif review_label:
            status = "REVIEWER_LABEL_ONLY"
        else:
            status = "NO_RESOLVED_REFERENCE"
        rows.append({"delivery": int(delivery), "delivery_id": q["delivery_id"],
                     "session_id": q["session_id"], "reviewer_first_contact": review_label,
                     "reviewer_source": r.get("review_source", ""),
                     "video_label": v.get("label", "") if video_label else "",
                     "video_source": v.get("label_source", "") if video_label else "",
                     "video_annotator": v.get("annotator", "") if video_label else "",
                     "video_first_contact_ms": v.get("first_contact_ms", "") if video_label else "",
                     "video_frame_start": v.get("frame_start", "") if video_label else "",
                     "video_frame_end": v.get("frame_end", "") if video_label else "",
                     "alignment_verified": bool(v.get("alignment_verified", "").lower() == "true"),
                     "reviewer_video_disagreement": disagreement,
                     "reference_status": status,
                     "exploratory_model_label_eligible": bool(review_label and not disagreement),
                     "event_level_evaluation_eligible": timed_video_reference,
                     "exclusion_reason": ("reviewer_video_conflict" if disagreement else
                                          "no_independent_contact_time_and_verified_alignment"
                                          if video_label and not timed_video_reference else
                                          "reviewer_label_is_not_timed_video_ground_truth"
                                          if review_label and not timed_video_reference else
                                          "no_resolved_contact_order" if not review_label and not video_label else "")})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path,
                        help="New CSV path; choose a path that does not overwrite source annotations")
    args = parser.parse_args()
    tables = ROOT / "outputs/tables"
    rows = inventory(tables)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Reference status:", dict(Counter(row["reference_status"] for row in rows)))
    print("Reviewer labels:", dict(Counter(row["reviewer_first_contact"] or "omitted" for row in rows)))
    print("Sessions with both reviewer classes:", sum(
        len({row["reviewer_first_contact"] for row in rows
             if row["session_id"] == session and row["reviewer_first_contact"]}) == 2
        for session in {row["session_id"] for row in rows}))
    print("Eligible timed video references:", sum(row["event_level_evaluation_eligible"] for row in rows))
    print("Wrote:", args.output)


if __name__ == "__main__":
    main()
