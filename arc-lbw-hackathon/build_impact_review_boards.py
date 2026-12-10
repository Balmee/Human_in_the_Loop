"""Build compact, labelled boards for reviewing phone frames near contact markers."""
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "outputs" / "tables"
SHEETS = ROOT / "outputs" / "figures" / "native_review"
OUTPUT = ROOT / "outputs" / "figures" / "impact_review_boards"
CAMERAS = ("iphone15", "iphone17", "app_behind_bowler")
TILE_W, TILE_H, LABEL_H = 220, 124, 22


def contact_frames(row):
    if row.get("contact_in_file") != "True" or not row.get("contact_video_s"):
        return []
    fps = float(row["average_fps"])
    center = round(float(row["contact_video_s"]) * fps)
    source = ROOT.parent / row["file"]
    start = max(0, center - 2)
    raw_frames = []
    if row["camera"] == "app_behind_bowler":
        start_s = start / fps
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{start_s:.6f}", "-i", str(source),
             "-frames:v", "5", "-vf", "scale=220:124:force_original_aspect_ratio=decrease,"
             "pad=220:124:(ow-iw)/2:(oh-ih)/2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True)
        frame_bytes = TILE_W * TILE_H * 3
        raw_frames = [Image.fromarray(np.frombuffer(result.stdout[index:index + frame_bytes],
                                                    dtype=np.uint8).reshape(TILE_H, TILE_W, 3))
                      for index in range(0, len(result.stdout) - frame_bytes + 1, frame_bytes)]
    else:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            return []
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(5):
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            x0, x1 = int(width * 0.23), int(width * 0.78)
            y0, y1 = int(height * 0.28), int(height * 0.96)
            frame = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            raw_frames.append(ImageOps.fit(Image.fromarray(frame), (TILE_W, TILE_H),
                                           method=Image.Resampling.LANCZOS, centering=(0.5, 0.58)))
        capture.release()
    output = []
    for offset, image in enumerate(raw_frames):
        frame_number = start + offset
        elapsed_ms = (frame_number / fps - float(row["contact_video_s"])) * 1000
        tile = Image.new("RGB", (TILE_W, TILE_H + LABEL_H), "white")
        tile.paste(image, (0, LABEL_H))
        ImageDraw.Draw(tile).text((3, 3), f"{frame_number} | {elapsed_ms:+.1f} ms", fill="black")
        output.append(tile)
    return output


def delivery_block(delivery, clips, font):
    width, height = TILE_W * 5, 32 + (TILE_H + LABEL_H + 20) * len(CAMERAS)
    block = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(block)
    draw.text((4, 3), f"Delivery {delivery}", fill="black", font=font)
    for row, camera in enumerate(CAMERAS):
        y = 32 + row * (TILE_H + LABEL_H + 20)
        draw.text((3, y), camera, fill="black", font=font)
        clip = clips.get(camera)
        if not clip:
            draw.text((TILE_W, y + 4), "No video clip", fill="gray", font=font)
            continue
        frames = contact_frames(clip)
        if not frames:
            text = "No usable contact window" if clip.get("contact_in_file") != "True" else "Could not decode"
            draw.text((TILE_W, y + 4), text, fill="gray", font=font)
            continue
        for col, tile in enumerate(frames):
            block.paste(tile, (col * TILE_W, y + 25))
    return block


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (TABLES / "video_audit.csv").open(newline="", encoding="utf-8-sig") as source:
        records = list(csv.DictReader(source))
    by_delivery = {}
    for row in records:
        by_delivery.setdefault(int(row["delivery"]), {})[row["camera"]] = row
    deliveries = sorted(by_delivery)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    per_block_w = TILE_W * 5
    per_block_h = 32 + (TILE_H + LABEL_H + 20) * len(CAMERAS)
    groups = [deliveries[index:index + 4] for index in range(0, len(deliveries), 4)]
    for number, group in enumerate(groups, start=1):
        board = Image.new("RGB", (per_block_w * 2, per_block_h * 2 + 30), "white")
        draw = ImageDraw.Draw(board)
        draw.text((8, 5), "Native-frame contact windows; timing is marker-estimated", fill="black", font=font)
        for index, delivery in enumerate(group):
            block = delivery_block(delivery, by_delivery[delivery], font)
            x = (index % 2) * per_block_w
            y = 30 + (index // 2) * per_block_h
            board.paste(block, (x, y))
        board.save(OUTPUT / f"board_{number:02d}.jpg", quality=92)
    print(f"Wrote {len(groups)} boards for {len(deliveries)} deliveries to {OUTPUT}")


if __name__ == "__main__":
    main()
