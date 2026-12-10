from collections import defaultdict
from pathlib import Path

from audit import ROOT, write_csv
from video_validation import read_csv, verified_annotation

CAMERAS = ("iphone15", "iphone17")


def in_clip(clip, marker):
    elapsed, duration = clip.get(f"{marker}_video_s"), clip.get("duration_s")
    return (clip.get("probe_status") == "ok" and bool(elapsed) and bool(duration)
            and 0 <= float(elapsed) < float(duration))


def review_queue(tables: Path):
    by_delivery = defaultdict(dict)
    for row in read_csv(tables / "video_audit.csv"):
        if row["camera"] in CAMERAS:
            by_delivery[int(row["delivery"])][row["camera"]] = row
    annotations = {int(row["delivery"]): row for row in read_csv(tables / "video_annotations.csv")}
    landmarks = {(int(row["delivery"]), row["camera"]): row
                 for row in read_csv(tables / "video_sync_landmarks.csv")
                 if row["landmark"] == "first pitch bounce"}
    queue = []
    for entry in read_csv(tables / "delivery_quality.csv"):
        delivery = int(entry["delivery"])
        annotation = annotations.get(delivery, {})
        visual_label = annotation.get("visual_verified") == "true"
        event_eligible = bool(verified_annotation(annotation) and annotation.get("first_contact_ms"))
        contact_views = sum(in_clip(by_delivery[delivery].get(cam, {}), "contact") for cam in CAMERAS)
        visible_bounces = sum(
            bool(landmarks.get((delivery, cam), {}).get("video_elapsed_start_s")) for cam in CAMERAS)
        bounce_views = sum(in_clip(by_delivery[delivery].get(cam, {}), "bounce") for cam in CAMERAS)
        reviewed = bool(annotation.get("annotator"))
        if event_eligible:
            priority, action, exclusion = 6, "review_complete", ""
        elif visual_label:
            priority, action, exclusion = 1, "find_independent_clock_landmark", "contact_time_unverified"
        elif visible_bounces == 2:
            priority, action, exclusion = 2, "recheck_contact_in_both_views", "contact_order_unverified"
        elif contact_views == 2 and bounce_views == 2 and not reviewed:
            priority, action, exclusion = 3, "review_bounce_then_contact", "clip_bounds_only"
        elif contact_views == 2:
            priority, action, exclusion = 4, "inspect_two_view_timing_or_occlusion", "no_verified_landmark_and_label"
        else:
            priority, action, exclusion = 5, "check_missing_view_or_marker", "fewer_than_two_in_range_contact_views"
        item = {"delivery": delivery, "priority": priority, "review_action": action,
                "exclusion_reason": exclusion, "in_range_contact_views": contact_views,
                "in_range_bounce_views": bounce_views, "visually_bracketed_bounce_views": visible_bounces,
                "visual_label": annotation.get("label", "UNAVAILABLE"), "visual_verified": visual_label,
                "label_source": annotation.get("label_source"), "annotator": annotation.get("annotator"),
                "label_confidence": annotation.get("label_confidence"),
                "contact_frame_start": annotation.get("frame_start"), "contact_frame_end": annotation.get("frame_end"),
                "annotation_notes": annotation.get("notes"), "timed_event_eligible": event_eligible}
        for cam in CAMERAS:
            clip = by_delivery[delivery].get(cam, {})
            mark = landmarks.get((delivery, cam), {})
            elapsed_start, elapsed_end = mark.get("video_elapsed_start_s"), mark.get("video_elapsed_end_s")
            native = tables.parent / "figures" / "native_review" / f"d{delivery}_{cam}_contact.jpg"
            values = {"file": clip.get("file"), "fps": clip.get("average_fps"),
                      "estimated_contact_s": clip.get("contact_video_s"),
                      "estimated_bounce_s": clip.get("bounce_video_s"),
                      "timing_status": mark.get("status") or clip.get("alignment_status"),
                      "bounce_frame_start": mark.get("frame_start"), "bounce_frame_end": mark.get("frame_end"),
                      "visible_bounce_start_s": elapsed_start, "visible_bounce_end_s": elapsed_end,
                      "visible_bounce_bracket_ms": round((float(elapsed_end) - float(elapsed_start)) * 1000, 1)
                      if elapsed_start and elapsed_end else None,
                      "bounce_offset_min_ms": mark.get("video_minus_tracker_min_ms"),
                      "bounce_offset_max_ms": mark.get("video_minus_tracker_max_ms"),
                      "clock_uncertainty_ms": clip.get("alignment_uncertainty_ms"),
                      "bounce_evidence": mark.get("evidence"),
                      "contact_evidence": native.relative_to(tables.parent).as_posix() if native.is_file() else ""}
            item.update({f"{cam}_{key}": value for key, value in values.items()})
        queue.append(item)
    queue.sort(key=lambda row: (row["priority"], row["delivery"]))
    write_csv(tables, "video_review_queue", queue)
    return queue


if __name__ == "__main__":
    rows = review_queue(ROOT / "outputs" / "tables")
    print(f"{len(rows)} deliveries queued for review")
