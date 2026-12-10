"""Export per-clip frame estimates and reviewed impact brackets."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "outputs" / "tables"

# These are manually reviewed single-view candidates, not verified first-contact
# labels. Frame numbers are local to the named video and must not be compared
# across cameras without synchronization.
CANDIDATES = {
    (7, "iphone15"): (6039, 6042, "Ball approaches the front pad and is briefly obscured; possible contact only."),
    (7, "iphone17"): (6118, 6120, "Ball approaches near the feet and becomes occluded; possible contact only."),
    (8, "iphone17"): (6011, 6013, "Ball is at the pad edge and then obscured; possible contact only."),
    (10, "iphone15"): (6096, 6098, "Ball passes near the bat/body; contact surface is unclear."),
    (58, "iphone15"): (208, 210, "Ball is low beside the front pad/feet, then obscured; possible contact only."),
    (58, "iphone17"): (208, 210, "Ball approaches and is occluded near the pad; possible contact only."),
    (59, "iphone17"): (185, 189, "Ball approaches the foot, is briefly obscured, then reappears; possible contact only."),
    (60, "iphone17"): (6036, 6040, "Ball is visible at the front pad/foot across the window; possible contact only."),
    (62, "iphone17"): (199, 202, "Ball reaches the front-foot area and is briefly obscured; possible contact only."),
    (65, "iphone15"): (197, 200, "Ball is low at the front pad/foot; possible contact only."),
    (66, "iphone17"): (6094, 6097, "Ball reaches the batter's foot/pad area and is obscured; possible contact only."),
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    annotations = {int(row["delivery"]): row
                   for row in read_rows(TABLES / "video_annotations.csv")}
    videos = read_rows(TABLES / "video_audit.csv")
    output = []
    for video in videos:
        delivery = int(video["delivery"])
        camera = video["camera"]
        annotation = annotations.get(delivery, {})
        fps = float(video["average_fps"]) if video.get("average_fps") else None
        elapsed = float(video["contact_video_s"]) if video.get("contact_video_s") else None
        in_file = video.get("contact_in_file") == "True"
        marker_frame = round(elapsed * fps) if in_file and elapsed is not None and fps else None
        reviewed_phone = camera in {"iphone15", "iphone17"} and bool(annotation.get("annotator"))
        annotation_camera = annotation.get("camera", "")
        relevant_annotation = reviewed_phone and camera in annotation_camera
        review_start = review_end = impact_start = impact_end = None
        if relevant_annotation and annotation.get("frame_start") and annotation.get("frame_end"):
            review_start = int(annotation["frame_start"])
            review_end = int(annotation["frame_end"])
            label = annotation.get("label", "UNAVAILABLE")
            if label == "PAD_ONLY" and annotation.get("visual_verified") == "true":
                impact_start, impact_end = review_start, review_end
                assessment = "VISUALLY_CONFIRMED_PAD_ONLY_BRACKET"
            elif label == "AMBIGUOUS":
                impact_start, impact_end = review_start, review_end
                assessment = "CONTACT_VISIBLE_ORDER_AMBIGUOUS"
            else:
                assessment = "NO_RESOLVABLE_IMPACT_IN_REVIEWED_BRACKET"
            note = annotation.get("notes", "")
        elif (delivery, camera) in CANDIDATES:
            impact_start, impact_end, note = CANDIDATES[(delivery, camera)]
            review_start, review_end = impact_start, impact_end
            assessment = "POSSIBLE_CONTACT_CANDIDATE_LOW_CONFIDENCE"
        elif in_file and marker_frame is not None and camera in {"iphone15", "iphone17"}:
            review_start, review_end = max(0, marker_frame - 2), marker_frame + 2
            assessment = "CENTERED_WINDOW_SCANNED_NO_DEFENSIBLE_IMPACT_FRAME"
            note = "Five native frames sampled around marker-estimated time; no independently timed impact assigned."
        elif in_file and camera == "app_behind_bowler":
            review_start, review_end = max(0, marker_frame - 2), marker_frame + 2
            assessment = "APP_MARKER_WINDOW_CLOCK_UNVERIFIED"
            note = "App recording start is unverified; frame window is a locator only."
        else:
            assessment = "NO_MARKER_WINDOW_IN_CLIP"
            note = "Contact marker falls outside the clip or timing is unavailable."
        output.append({
            "delivery": delivery,
            "camera": camera,
            "file": video["file"],
            "fps": fps,
            "contact_marker_elapsed_s": elapsed,
            "contact_marker_frame_estimate_0_based": marker_frame,
            "review_window_start_0_based": review_start,
            "review_window_end_0_based": review_end,
            "impact_bracket_start_0_based": impact_start,
            "impact_bracket_end_0_based": impact_end,
            "frame_assessment": assessment,
            "visual_label": annotation.get("label", "UNAVAILABLE") if relevant_annotation else "",
            "timing_alignment": video.get("alignment_status", "unknown"),
            "cross_camera_sync_verified": False,
            "notes": note,
        })
    path = TABLES / "video_impact_frames.csv"
    fields = list(output[0]) if output else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} per-video rows to {path}")
    for label in sorted({row["frame_assessment"] for row in output}):
        print(label, sum(row["frame_assessment"] == label for row in output))


if __name__ == "__main__":
    main()
