import argparse
import csv
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import ROOT


def frame_elapsed_s(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)],
        check=True, capture_output=True, text=True)
    pts = np.array([float(f["best_effort_timestamp_time"]) for f in json.loads(probe.stdout)["frames"]])
    return pts - pts[0]


def native_review(row, marker, before, after, crop=None):
    path = ROOT.parent / row["file"]
    elapsed = frame_elapsed_s(path)
    target = float(row[f"{marker}_video_s"])
    center = int(np.argmin(abs(elapsed - target)))
    start, end = max(0, center - before), min(len(elapsed) - 1, center + after)
    width, height = (640, 360) if crop is None else (crop[0], crop[1])
    transform = "scale=640:360" if crop is None else "crop=" + ":".join(map(str, crop))
    frames = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
         f"select=between(n\\,{start}\\,{end}),{transform}", "-fps_mode", "passthrough",
         "-frames:v", str(end - start + 1), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True).stdout
    frames = np.frombuffer(frames, dtype=np.uint8).reshape(-1, height, width, 3)
    assert len(frames) == end - start + 1
    n_rows = (len(frames) + 3) // 4
    figure, axes = plt.subplots(n_rows, 4, squeeze=False, figsize=(16, n_rows * 2.6))
    for panel in axes.flat:
        panel.axis("off")
    for index, (panel, frame) in enumerate(zip(axes.flat, frames), start):
        panel.imshow(frame)
        panel.set_title(f"{index}  |  {elapsed[index]:.4f} s  |  {(elapsed[index]-target)*1000:+.1f} ms")
    figure.suptitle(f"Delivery {row['delivery']} / {row['camera']} / {marker} / native frames")
    figure.tight_layout()
    target_dir = ROOT / "outputs/figures/native_review"
    target_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(target_dir / f"d{row['delivery']}_{row['camera']}_{marker}.jpg", dpi=125)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("delivery", type=int)
    parser.add_argument("marker", choices=("bounce", "contact"))
    parser.add_argument("--camera", choices=("iphone15", "iphone17"))
    parser.add_argument("--before", type=int, default=6)
    parser.add_argument("--after", type=int, default=6)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("W", "H", "X", "Y"))
    args = parser.parse_args()
    with (ROOT / "outputs/tables/video_audit.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if (int(row["delivery"]) == args.delivery and row["camera"] in ("iphone15", "iphone17")
                    and (args.camera is None or row["camera"] == args.camera)
                    and row[f"{args.marker}_video_s"]):
                native_review(row, args.marker, args.before, args.after, args.crop)
