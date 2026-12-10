"""Screen all supplied deliveries for video-based metric 3D collision evaluation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2

from audit import ROOT, write_csv
from delivery_12_stereo_check import descriptors, mutual_count
from video_validation import read_csv

PHONES = ("iphone15", "iphone17")


def in_clip(clip, field):
    return (clip.get("probe_status") == "ok" and bool(clip.get(field)) and
            bool(clip.get("duration_s")) and 0 <= float(clip[field]) < float(clip["duration_s"]))


def nominal_anchor(video, field):
    return min(int(video["frame_count"]) - 1, round(float(video[field]) * float(video["average_fps"])))


def inspect(delivery, clips, landmarks, reference):
    cameras = [clips.get(camera, {}) for camera in PHONES]
    available = sum(clip.get("probe_status") == "ok" for clip in cameras)
    contact_views = sum(in_clip(clip, "contact_video_s") for clip in cameras)
    bounce_views = sum(in_clip(clip, "bounce_video_s") for clip in cameras)
    item = {"delivery": delivery, "phone_clips_available": available,
            "contact_marker_in_phone_clips": contact_views, "bounce_marker_in_phone_clips": bounce_views,
            "visually_bracketed_bounce_views": sum(
                bool(landmarks.get((delivery, camera), {}).get("video_elapsed_start_s")) for camera in PHONES),
            "reviewer_contact_order": reference.get("reviewer_first_contact"),
            "reviewer_disagreement": reference.get("reviewer_disagreement"),
            "metric_calibration_verified": False, "frame_sync_verified": False,
            "collision_evaluated": False, "collision_result": "UNAVAILABLE"}
    if available < 2:
        return {**item, "status": "missing_second_phone_view"}
    anchor = ("contact_video_s" if contact_views == 2 else
              "bounce_video_s" if bounce_views == 2 else None)
    if anchor is None:
        return {**item, "status": "no_shared_marker_window"}
    frames = [nominal_anchor(clip, anchor) for clip in cameras]
    item.update(screening_anchor=anchor, iphone15_nominal_frame=frames[0], iphone17_nominal_frame=frames[1])
    try:
        features = []
        for clip, frame in zip(cameras, frames, strict=True):
            width, height = int(clip["width"]), int(clip["height"])
            # Exclude the central action region. Remaining texture is still unverified.
            region = (int(.30 * width), int(.27 * height), int(.64 * width), height)
            feature = descriptors(ROOT.parent / clip["file"], frame, region)
            if feature[0] is None or len(feature[0]) < 2:
                return {**item, "status": "insufficient_image_features"}
            features.append(feature)
        for ratio, label in ((.72, "strict"), (.80, "loose")):
            all_pairs, candidates = mutual_count(*features, ratio)
            item[f"{label}_mutual_matches"] = all_pairs
            item[f"{label}_static_candidates"] = candidates
    except (RuntimeError, cv2.error) as error:
        return {**item, "status": "frame_screen_failed", "screen_error": str(error)}
    return {**item, "status": "camera_calibration_and_sync_unverified"}


def main():
    tables = ROOT / "outputs/tables"
    sessions = read_csv(tables / "delivery_quality.csv")
    by_delivery = {}
    for row in read_csv(tables / "video_audit.csv"):
        by_delivery.setdefault(int(row["delivery"]), {})[row["camera"]] = row
    landmarks = {(int(row["delivery"]), row["camera"]): row
                 for row in read_csv(tables / "video_sync_landmarks.csv")
                 if row["landmark"] == "first pitch bounce"}
    references = {int(row["delivery"]): row for row in read_csv(tables / "reviewer_contact_labels.csv")}
    cv2.setNumThreads(1)
    def inspect_delivery(row):
        delivery = int(row["delivery"])
        return inspect(delivery, by_delivery.get(delivery, {}), landmarks, references.get(delivery, {}))
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(inspect_delivery, sessions))
    write_csv(tables, "stereo_dataset_feasibility", rows)
    print("Status:", dict(Counter(row["status"] for row in rows)))
    print("Two phone clips:", sum(row["phone_clips_available"] == 2 for row in rows))
    print("Contact marker inside both clips:", sum(row["contact_marker_in_phone_clips"] == 2 for row in rows))
    print("Bounce bracketed in both views:", sum(row["visually_bracketed_bounce_views"] == 2 for row in rows))
    checked = [row for row in rows if "strict_static_candidates" in row]
    for key in ("strict_static_candidates", "loose_static_candidates"):
        if checked:
            counts = sorted(row[key] for row in checked)
            print(key, "min/median/max", counts[0], counts[len(counts)//2], counts[-1])


if __name__ == "__main__":
    main()
