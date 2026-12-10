import csv
import json
import subprocess
from pathlib import Path

from audit import run, write_csv


def align(database, tables, videos, quality, review_directory):
    by_delivery = {row["delivery"]: row for row in quality}
    rows = []
    for video in videos:
        delivery = by_delivery[video["delivery"]]
        start = video["clip_start_t_ms"]
        basis = "clip_first_frame"
        if start is None:
            start = video["app_video_start_t_ms"]
            basis = "app_recording_start_unverified"
        offsets = {f"{key}_video_s": (delivery[f"{key}_t_ms"] - start) / 1000
                   if start is not None and delivery[f"{key}_t_ms"] is not None else None
                   for key in ("release", "bounce", "contact")}
        file = database.parent / video["file"]
        duration = None
        if file.is_file():
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "json", str(file)], capture_output=True, text=True, check=True)
            value = json.loads(probe.stdout)["format"].get("duration")
            if value not in (None, "N/A"):
                duration = float(value)
        contact = offsets["contact_video_s"]
        rows.append({**dict(video), **offsets, "alignment_basis": basis,
                     "exists": file.is_file(), "duration_s": duration,
                     "contact_in_file": duration is not None and contact is not None and 0 <= contact < duration})
    write_csv(tables, "video_alignment", rows)

    review_directory.mkdir(parents=True, exist_ok=True)
    sample = []
    for row in rows:
        if row["camera"] == "iphone15" and row["contact_in_file"]:
            sample.append(row)
    if len(sample) > 10:
        sample = [sample[round(i * (len(sample) - 1) / 9)] for i in range(10)]
    for row in sample:
        start = max(0, row["contact_video_s"] - 0.2)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i",
                        str(database.parent / row["file"]), "-vf",
                        "fps=20,scale=320:-2,tile=4x2", "-frames:v", "1",
                        str(review_directory / f"delivery_{row['delivery']}.jpg")], check=True)

    annotations = review_directory.parent / "annotations.csv"
    if not annotations.exists():
        with annotations.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["delivery", "label", "first_contact_ms", "second_contact_ms",
                             "label_source", "annotator", "label_confidence", "notes"])
            for row in quality:
                writer.writerow([row["delivery"], "UNAVAILABLE", "", "", "", "", "",
                                 "No independently verified contact annotation"])
    return rows, annotations


if __name__ == "__main__":
    _, database, tables, _, _, videos, quality = run()
    align(database, tables, videos, quality, tables.parent / "video_review")
