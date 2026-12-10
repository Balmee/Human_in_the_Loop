"""Reproduce the local bounce-anchored interval check for reviewed delivery 12."""
import sqlite3
from contextlib import closing

from audit import ROOT, write_csv
from native_review import frame_elapsed_s
from video_validation import read_csv


def main():
    tables = ROOT / "outputs/tables"
    delivery = "12"
    annotation = next(row for row in read_csv(tables / "video_annotations.csv")
                      if row["delivery"] == delivery)
    if annotation["label"] != "PAD_ONLY" or annotation["visual_verified"] != "true":
        raise ValueError("Delivery 12 needs a visually verified pad-only annotation")
    clips = {row["camera"]: row for row in read_csv(tables / "video_audit.csv")
             if row["delivery"] == delivery}
    marks = [row for row in read_csv(tables / "video_sync_landmarks.csv")
             if row["delivery"] == delivery and row["landmark"] == "first pitch bounce"]
    with closing(sqlite3.connect((ROOT.parent / "lbw.sqlite").as_uri() + "?mode=ro", uri=True)) as conn:
        timestamps = dict(conn.execute("SELECT idx, t_ms FROM samples WHERE delivery = ?", (delivery,)))
    origin = timestamps[328]  # Last sample before the clipped bounce onset at 329.
    bounce_width = timestamps[329] - origin
    bounds = {}
    for mark in marks:
        camera = mark["camera"]
        elapsed = frame_elapsed_s(ROOT.parent / clips[camera]["file"])
        bounce_start, bounce_end = (elapsed[int(mark[key])] for key in ("frame_start", "frame_end"))
        contact_start, contact_end = (elapsed[int(annotation[key])] for key in ("frame_start", "frame_end"))
        # Subtract the full bounce bracket, then add the raw onset bracket [0, bounce_width].
        bounds[camera] = ((contact_start - bounce_end) * 1000,
                          bounce_width + (contact_end - bounce_start) * 1000)
    if set(bounds) != {"iphone15", "iphone17"}:
        raise ValueError("Both phone bounce brackets are required")
    shared = max(bound[0] for bound in bounds.values()), min(bound[1] for bound in bounds.values())
    if shared[0] > shared[1]:
        raise ValueError("The camera constraints do not overlap")
    bounds["shared"] = shared

    rows = []
    for event in read_csv(tables / "impact_candidates.csv"):
        if event["delivery"] != delivery:
            continue
        peak = float(event["event_time_ms"]) - origin
        window = tuple(timestamps[int(event[key])] - origin
                       for key in ("window_first_idx", "window_last_idx"))
        core = tuple(peak + float(event[key]) for key in ("group_start_ms", "group_end_ms"))
        for scope, bracket in bounds.items():
            rows.append({"delivery": delivery, "verified_visual_label": annotation["label"],
                         "event_id": event["event_id"], "camera_constraint": scope,
                         "reference_sample_idx": 328, "reference_sensor_t_ms": origin,
                         "bounce_onset_end_ms_relative": bounce_width,
                         "video_contact_start_ms_relative": bracket[0],
                         "video_contact_end_ms_relative": bracket[1],
                         "candidate_peak_ms_relative": peak,
                         "candidate_window_start_ms_relative": window[0],
                         "candidate_window_end_ms_relative": window[1],
                         "candidate_core_start_ms_relative": core[0],
                         "candidate_core_end_ms_relative": core[1],
                         "window_overlap": max(window[0], bracket[0]) <= min(window[1], bracket[1]),
                         "core_overlap": max(core[0], bracket[0]) <= min(core[1], bracket[1]),
                         "clipping_flag": event["clipping_flag"]})
    write_csv(tables, "delivery_12_interval_comparison", rows)


if __name__ == "__main__":
    main()
