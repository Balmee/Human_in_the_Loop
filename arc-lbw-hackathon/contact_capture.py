"""Prepare blind contact review, then adjudicate independent timed readings."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from audit import ROOT
from video_validation import read_csv


SURFACES = {"BAT_FIRST", "PAD_FIRST"}
REFERENCES = SURFACES | {"SIMULTANEOUS", "NO_CONTACT", "AMBIGUOUS", "UNAVAILABLE"}
REVIEW_FIELDS = ("reviewer_id", "label", "first_lo_ms", "first_hi_ms", "second_surface",
                 "second_lo_ms", "second_hi_ms", "second_unresolved", "notes")


def save_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def capture_manifest(path):
    data = path.read_bytes()
    rows = json.loads(data)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Capture manifest must be a non-empty list")
    deliveries, sessions = {}, {}
    for row in rows:
        key, session, split = (row.get(key) for key in ("delivery_id", "session_id", "split"))
        if not all(isinstance(v, str) and v.strip() for v in (key, session)) or split not in {"development", "holdout"}:
            raise ValueError("Each capture needs a delivery ID, session ID and development or holdout split")
        if key in deliveries or sessions.setdefault(session, split) != split:
            raise ValueError("Delivery IDs must be unique and sessions must belong to one split")
        sync = row.get("sync_error_ms")
        if sync is not None and (type(sync) not in (int, float) or not math.isfinite(sync) or sync < 0):
            raise ValueError(f"{key}: sync_error_ms needs a finite nonnegative value")
        deliveries[key] = row
    return deliveries, hashlib.sha256(data).hexdigest()


def historical_manifest():
    tables = ROOT / "outputs/tables"
    videos = {(r["delivery"], r["camera"]): r["file"] for r in read_csv(tables / "video_audit.csv")
              if r["exists"].lower() == "true"}
    return [dict(delivery_id=r["delivery_id"], session_id=r["session_id"], split="development",
                 camera_a=videos.get((r["delivery"], "iphone15")),
                 camera_b=videos.get((r["delivery"], "iphone17")), sync_error_ms=None,
                 calibration_id=None) for r in read_csv(tables / "delivery_quality.csv")]


def packet(deliveries, clips_root, output):
    for key, row in deliveries.items():
        for name in ("camera_a", "camera_b"):
            path = row.get(name)
            if path and not (clips_root / path).is_file():
                raise ValueError(f"{key}: missing {name} clip {path}")
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("delivery_id", "camera_a", "camera_b", *REVIEW_FIELDS))
        writer.writeheader()
        for key, row in sorted(deliveries.items()):
            clips = {name: row.get(name) or "" for name in ("camera_a", "camera_b")}
            writer.writerow(dict(delivery_id=key, **clips))


def interval(row, prefix):
    values = [row.get(f"{prefix}_{part}_ms", "").strip() for part in ("lo", "hi")]
    if not any(values):
        return None
    try:
        lo, hi = map(float, values)
    except ValueError as exc:
        raise ValueError(f"{prefix} needs two numeric times") from exc
    if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo:
        raise ValueError(f"{prefix} needs an ordered finite interval")
    return [lo, hi]


def load_reviews(path, deliveries):
    result = {}
    for row in read_csv(path):
        label = row["label"].strip().upper()
        if not label:
            continue
        key, reviewer = row["delivery_id"], row["reviewer_id"].strip()
        if key not in deliveries or key in result or not reviewer or label not in REFERENCES:
            raise ValueError(f"{key}: invalid or duplicate review")
        first, second = interval(row, "first"), interval(row, "second")
        surface = row.get("second_surface", "").strip().upper()
        unresolved = row.get("second_unresolved", "").strip().lower()
        if unresolved not in {"", "yes", "no"} or (second and unresolved == "yes"):
            raise ValueError(f"{key}: use second_unresolved=yes only without a confirmed second interval")
        if bool(second) != bool(surface) or surface not in {"", "BAT", "PAD"}:
            raise ValueError(f"{key}: second contact requires an interval and surface")
        if second and (label not in SURFACES or first is None or first[1] >= second[0]):
            raise ValueError(f"{key}: a second contact requires two separated, ordered intervals")
        result[key] = dict(reviewer_id=reviewer, label=label, first=first, second=second,
                           second_surface=surface, second_unresolved=unresolved == "yes")
    return result


def adjudicate(deliveries, first, second):
    results = {}
    for key, capture in deliveries.items():
        a, b = first.get(key), second.get(key)
        result = dict(label="UNAVAILABLE", reason="two_reviews_required", contacts=[], reviewers=[])
        results[key] = result
        if a is None or b is None:
            continue
        if a["reviewer_id"].casefold() == b["reviewer_id"].casefold():
            raise ValueError(f"{key}: reviewer IDs must be distinct")
        result["reviewers"] = [a["reviewer_id"], b["reviewer_id"]]
        label = a["label"]
        if label != b["label"]:
            result.update(label="AMBIGUOUS", reason="reviewers_disagree_on_first_contact")
            continue
        if label in {"UNAVAILABLE", "AMBIGUOUS"}:
            result.update(label=label, reason="reviewers_could_not_resolve_contact")
            continue
        sync = capture.get("sync_error_ms")
        if (not capture.get("camera_a") or not capture.get("camera_b") or
                capture["camera_a"] == capture["camera_b"] or sync is None):
            result.update(reason="two_views_and_measured_shared_clock_required")
            continue
        if label in SURFACES | {"SIMULTANEOUS"} and not (a["first"] and b["first"]):
            result.update(reason="independent_first_contact_intervals_required")
            continue
        if a["first"] and b["first"] and max(a["first"][0], b["first"][0]) > min(a["first"][1], b["first"][1]) + 2 * sync:
            result.update(label="AMBIGUOUS", reason="reviewers_disagree_on_first_contact_time")
            continue
        result.update(label=label, reason="two_reviewers_agree")
        if label not in SURFACES:
            continue
        result["contact_count_resolved"] = not (a["second"] or b["second"] or
                                                a.get("second_unresolved") or b.get("second_unresolved"))
        for name, surface in (("first", label.split("_")[0]), ("second", a["second_surface"])):
            x, y = a[name], b[name]
            if not (x and y and (name == "first" or surface == b["second_surface"])):
                if name == "second" and (x or y):
                    result["reason"] = "reviewers_disagree_on_second_contact"
                continue
            if max(x[0], y[0]) > min(x[1], y[1]) + 2 * sync:
                result["reason"] = "reviewers_disagree_on_second_contact_time"
                continue
            bound = [min(x[0], y[0]) - sync, max(x[1], y[1]) + sync]
            if name == "second" and bound[0] <= result["contacts"][0]["interval_ms"][1]:
                result.update(label="AMBIGUOUS", reason="contact_intervals_overlap", contacts=[])
                break
            result["contacts"].append(dict(surface=surface, interval_ms=bound))
            if name == "second":
                result["contact_count_resolved"] = True
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    history = commands.add_parser("historical-manifest")
    history.add_argument("output", type=Path)
    blind = commands.add_parser("packet")
    blind.add_argument("manifest", type=Path)
    blind.add_argument("output", type=Path)
    blind.add_argument("--clips-root", type=Path, default=ROOT.parent)
    blind.add_argument("--split", choices=("development", "holdout"), required=True)
    combine = commands.add_parser("adjudicate")
    for name in ("manifest", "review_a", "review_b", "output"):
        combine.add_argument(name, type=Path)
    combine.add_argument("--split", choices=("development", "holdout"), required=True)
    args = parser.parse_args()
    if args.command == "historical-manifest":
        save_json(args.output, historical_manifest())
        return
    deliveries, digest = capture_manifest(args.manifest)
    deliveries = {key: row for key, row in deliveries.items() if row["split"] == args.split}
    if args.command == "packet":
        packet(deliveries, args.clips_root, args.output)
    else:
        results = adjudicate(deliveries, load_reviews(args.review_a, deliveries), load_reviews(args.review_b, deliveries))
        save_json(args.output, dict(manifest_sha256=digest, split=args.split,
                                    source="independent_timed_review", references=results))


if __name__ == "__main__":
    main()
