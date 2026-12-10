"""Generate side-by-side screening frames for deliveries omitted from the review."""
from collections import defaultdict

import cv2
from PIL import Image, ImageDraw

from audit import ROOT, write_csv
from video_validation import read_csv

CAMERAS = ("iphone15", "iphone17")
CROPS = {"iphone15": (550, 340, 1320, 975), "iphone17": (420, 300, 1190, 935)}
OFFSETS = (-.15, -.083, -.017, .050, .117)


def frames(clip, center, wide):
    path = ROOT.parent / clip["file"]
    fps = float(clip["average_fps"])
    capture = cv2.VideoCapture(str(path))
    output = []
    try:
        for offset in OFFSETS:
            number = max(0, min(int(clip["frame_count"])-1, round((center + offset)*fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, frame = capture.read()
            if not ok:
                output.append((number, None))
                continue
            if not wide:
                left, top, right, bottom = CROPS[clip["camera"]]
                frame = frame[top:bottom, left:right]
            thumb = cv2.resize(frame, (218, 180), interpolation=cv2.INTER_AREA)
            output.append((number, Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))))
    finally:
        capture.release()
    return output


def main():
    tables = ROOT / "outputs/tables"
    directory = ROOT / "outputs/figures/omitted_review"
    directory.mkdir(parents=True, exist_ok=True)
    targets = [int(row["delivery"]) for row in read_csv(tables / "reviewer_contact_labels.csv")
               if row["review_status"] == "omitted"]
    clips = defaultdict(dict)
    for row in read_csv(tables / "video_audit.csv"):
        if int(row["delivery"]) in targets and row["camera"] in CAMERAS and row["probe_status"] == "ok":
            clips[int(row["delivery"])][row["camera"]] = row
    output = []
    for delivery in targets:
        sources = clips[delivery]
        item = {"delivery": delivery, "phone_views_available": len(sources)}
        if len(sources) != 2:
            output.append({**item, "screen_status": "insufficient_phone_views"})
            continue
        sheet = Image.new("RGB", (1090, 416), "#151a18")
        draw = ImageDraw.Draw(sheet)
        for i, camera in enumerate(CAMERAS):
            clip = sources[camera]
            if clip["contact_video_s"]:
                center, basis = float(clip["contact_video_s"]), "tracked-contact window"
            elif clip["bounce_video_s"]:
                center, basis = float(clip["bounce_video_s"]) + .16, "bounce + 0.16 s (review cue)"
            else:
                center, basis = float(clip["release_video_s"] or 2.4) + .85, "release + 0.85 s (review cue)"
            item[f"{camera}_window_s"] = center
            item[f"{camera}_file"] = clip["file"]
            y = i * 208
            draw.text((6,y+3),f"{delivery}  /  {camera}  /  {basis}",fill="white")
            for j,(number,frame) in enumerate(frames(clip,center,False)):
                if frame is not None:
                    sheet.paste(frame,(218*j,y+20))
                    draw.text((218*j+4,y+184),str(number),fill="white",stroke_width=2,stroke_fill="black")
        path = directory / f"delivery_{delivery}.jpg"
        sheet.save(path,quality=93)
        output.append({**item, "screen_status": "paired_contact_window_extracted",
                       "evidence": path.relative_to(ROOT / "outputs").as_posix()})
    write_csv(tables,"omitted_video_screening",output)
    print(f"Inventory: {len(output)} deliveries, {sum(bool(r.get('evidence')) for r in output)} paired sheets")


if __name__ == "__main__":
    main()
