import csv
import json
import subprocess
from collections import defaultdict
from fractions import Fraction

from audit import ROOT, run, write_csv

LABELS = {"PAD_ONLY", "BAT_ONLY", "BAT_THEN_PAD", "PAD_THEN_BAT",
          "OTHER_CONTACT", "NO_CONTACT", "AMBIGUOUS", "UNAVAILABLE"}
ANNOTATION_FIELDS = ("delivery", "label", "first_contact_ms", "second_contact_ms",
                     "label_source", "annotator", "label_confidence", "notes",
                     "camera", "frame_start", "frame_end", "alignment_verified", "visual_verified")
ANGLES = {"iphone15": "side-on (documented)", "iphone17": "second phone angle",
          "app_behind_bowler": "behind bowler"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def verified_annotation(annotation):
    return (annotation.get("label") in LABELS - {"AMBIGUOUS", "UNAVAILABLE"} and
            annotation.get("visual_verified") == "true" and
            all(annotation.get(key) for key in ("label_source", "annotator", "label_confidence",
                                                 "camera", "frame_start", "frame_end")) and
            annotation.get("alignment_verified", "").lower() == "true")


def delivery_validation(tables, annotations):
    contact_orders = {"PAD_ONLY": "PAD_FIRST", "PAD_THEN_BAT": "PAD_FIRST",
                      "BAT_ONLY": "BAT_FIRST", "BAT_THEN_PAD": "BAT_FIRST"}
    rows = []
    for decision in read_csv(tables / "decisions.csv"):
        annotation = annotations.get(int(decision["delivery"]), {})
        label = annotation.get("label", "UNAVAILABLE")
        verified = (label in contact_orders and annotation.get("visual_verified") == "true" and
                    all(annotation.get(key) for key in ("label_source", "annotator", "label_confidence",
                                                         "camera", "frame_start", "frame_end")))
        expected = contact_orders[label] if verified else ""
        actual = decision["contact_class"]
        rows.append({"delivery": decision["delivery"], "video_label": label,
                     "verified_video_contact_order": expected, "sensor_contact_class": actual,
                     "video_evidence": annotation.get("label_source"),
                     "comparison": ("abstained" if actual == "UNCERTAIN" else
                                    "agreed" if actual == expected else "disagreed")
                     if verified else "excluded_unverified",
                     "timed_event_comparison_eligible": bool(verified and verified_annotation(annotation)
                                                              and annotation.get("first_contact_ms"))})
    write_csv(tables, "video_delivery_validation", rows)


def probe_video(path):
    if not path.is_file():
        return {"probe_status": "missing"}
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "format=duration:stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,start_time",
         "-of", "json", str(path)], capture_output=True, text=True)
    if result.returncode:
        return {"probe_status": "unreadable"}
    data = json.loads(result.stdout)
    if not data.get("streams"):
        return {"probe_status": "no_video_stream"}
    stream = data["streams"][0]
    rate = stream.get("avg_frame_rate")
    duration = data.get("format", {}).get("duration")
    frames = stream.get("nb_frames")
    frame_count_basis = "container_metadata"
    if frames in (None, "N/A"):
        count = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True)
        frames = count.stdout.strip()
        frame_count_basis = "decoded" if frames.isdecimal() else "unknown"
    return {"probe_status": "ok", "width": stream.get("width"), "height": stream.get("height"),
            "average_fps": float(Fraction(rate)) if rate and rate != "0/0" else None,
            "nominal_rate": stream.get("r_frame_rate"),
            "frame_count": int(frames) if frames and frames.isdecimal() else None,
            "frame_count_basis": frame_count_basis,
            "stream_start_s": stream.get("start_time"),
            "duration_s": float(duration) if duration not in (None, "N/A") else None}


def audit_video(database, tables, videos, quality):
    by_delivery = {row["delivery"]: row for row in quality}
    rows = []
    for video in videos:
        delivery = by_delivery[video["delivery"]]
        start = video["clip_start_t_ms"]
        basis = "phone_first_frame_metadata"
        if start is None:
            start = video["app_video_start_t_ms"]
            basis = "app_recording_start_unverified"
        offsets = {f"{key}_video_s": (delivery[f"{key}_t_ms"] - start) / 1000
                   if start is not None and delivery[f"{key}_t_ms"] is not None else None
                   for key in ("release", "bounce", "contact")}
        path = database.parent / video["file"]
        details = probe_video(path)
        contact, duration = offsets["contact_video_s"], details.get("duration_s")
        rows.append({**dict(video), **offsets, **details,
                     "camera_angle": ANGLES.get(video["camera"], "unknown"),
                     "alignment_basis": basis, "clock_start_ms": start,
                     "alignment_status": "metadata_only" if start is not None else "unknown",
                     "alignment_uncertainty_ms": None,
                     "exists": path.is_file(),
                     "contact_in_file": duration is not None and contact is not None and 0 <= contact < duration})
    write_csv(tables, "video_audit", rows)
    return rows


def frame_sheet(source, destination, center, fps):
    # Decode consecutive source frames; average FPS is used only to estimate a window.
    start = max(0, center - 6 / fps)
    filters = "scale=320:-2,tile=4x3:nb_frames=12"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.6f}", "-i", str(source),
                    "-map", "0:v:0", "-vf", filters, "-frames:v", "1", str(destination)], check=True)


def compare(database, tables, audit, quality, candidates, extract=False, delivery_filter=None):
    directory = tables.parent / "figures" / "video_contact_sheets"
    directory.mkdir(parents=True, exist_ok=True)
    annotations_path = tables / "video_annotations.csv"
    if not annotations_path.exists():
        write_csv(tables, "video_annotations",
                  ({**dict.fromkeys(ANNOTATION_FIELDS), "delivery": row["delivery"],
                    "label": "UNAVAILABLE", "notes": "No verified annotation"} for row in quality))
    annotations = {}
    for row in read_csv(annotations_path):
        delivery = int(row["delivery"])
        if delivery in annotations or row["label"] not in LABELS:
            raise ValueError(f"Duplicate delivery or invalid label in {annotations_path}: {delivery}")
        annotations[delivery] = row

    by_delivery = defaultdict(list)
    for row in audit:
        by_delivery[int(row["delivery"])].append(row)
    output = []
    for event in candidates:
        delivery = int(event["delivery"])
        event_time = float(event["event_time_ms"])
        annotation = annotations.get(delivery, {})
        label = annotation.get("label", "UNAVAILABLE")
        qualified = verified_annotation(annotation)
        first = annotation.get("first_contact_ms")
        verified_dt = event_time - float(first) if qualified and first else None
        reference = {"human_label": label, "human_label_source": annotation.get("label_source"),
                     "human_label_confidence": annotation.get("label_confidence"),
                     "human_annotator": annotation.get("annotator"),
                     "human_camera": annotation.get("camera"),
                     "human_frame_start": annotation.get("frame_start"),
                     "human_frame_end": annotation.get("frame_end"),
                     "human_alignment_verified": qualified,
                     "verified_first_contact_delta_ms": verified_dt}
        emitted = False
        for clip in by_delivery[delivery]:
            start, duration, fps = (clip.get(key) for key in
                                    ("clock_start_ms", "duration_s", "average_fps"))
            elapsed = (event_time - float(start)) / 1000 if start not in (None, "") else None
            if (elapsed is None or not duration or not fps or
                    not 0 <= elapsed < float(duration) or clip["camera"] == "app_behind_bowler"):
                continue
            fps = float(fps)
            name = f"d{delivery}_e{event['event_id']}_{clip['camera']}.jpg"
            sheet = directory / name
            if extract and (delivery_filter is None or delivery in delivery_filter):
                frame_sheet(database.parent / clip["file"], sheet, elapsed, fps)
            output.append({"delivery": delivery, "tag": event["tag"], "event_id": event["event_id"],
                           "event_time_ms": event_time, "camera": clip["camera"], "video_file": clip["file"],
                           "estimated_elapsed_s": elapsed, "approx_frame_zero_based": round(elapsed * fps),
                           "alignment_status": "metadata_only",
                           "contact_sheet": str(sheet.relative_to(tables.parent)) if sheet.exists() else "",
                           "sensor_contact_class": "UNCERTAIN", "sensor_clipping_flag": event["clipping_flag"],
                           "automated_cv_result": "", **reference,
                           "comparison_status": ("sensor_abstained" if verified_dt is not None and abs(verified_dt) <= 25
                                                 else "no_verified_time_match")})
            emitted = True
        if not emitted:
            output.append({"delivery": delivery, "tag": event["tag"], "event_id": event["event_id"],
                           "event_time_ms": event_time, "alignment_status": "no_usable_phone_offset",
                           "sensor_contact_class": "UNCERTAIN", "sensor_clipping_flag": event["clipping_flag"],
                           **reference,
                           "comparison_status": "no_verified_time_match"})
    write_csv(tables, "sensor_video_comparison", output)
    delivery_validation(tables, annotations)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-audit", action="store_true")
    parser.add_argument("--compare-only", action="store_true", help="Refresh tables without extracting sheets")
    parser.add_argument("--delivery", type=int, action="append",
                        help="Extract sheets for a delivery (repeat to select multiple)")
    args = parser.parse_args()
    _, database, tables, _, _, videos, quality = run()
    audit = (read_csv(tables / "video_audit.csv") if args.reuse_audit
             else audit_video(database, tables, videos, quality))
    output = compare(database, tables, audit, quality, read_csv(tables / "impact_candidates.csv"),
                     extract=not args.compare_only, delivery_filter=args.delivery)
    print(f"{len(audit)} clips audited, {len(output)} event/clip comparison rows")
