"""Check whether delivery 12 supplies shared static calibration features."""
import cv2

from audit import ROOT, write_csv
from video_validation import read_csv


def descriptors(path, frame, exclusion):
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"Cannot decode frame {frame} of {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.SIFT_create(nfeatures=6000)
    points, vectors = detector.detectAndCompute(gray, None)
    x0, y0, x1, y1 = exclusion
    static = [index for index, point in enumerate(points)
              if not (x0 <= point.pt[0] <= x1 and y0 <= point.pt[1] <= y1)]
    return vectors, set(static)


def mutual_count(left, right, ratio):
    matcher = cv2.BFMatcher()
    def qualified(a, b):
        return {first.queryIdx: first.trainIdx
                for first, second in matcher.knnMatch(a, b, k=2)
                if first.distance < ratio * second.distance}
    forward, reverse = qualified(left[0], right[0]), qualified(right[0], left[0])
    pairs = [(a, b) for a, b in forward.items() if reverse.get(b) == a]
    return len(pairs), sum(a in left[1] and b in right[1] for a, b in pairs)


def main():
    tables = ROOT / "outputs/tables"
    clips = {row["camera"]: ROOT.parent / row["file"] for row in
             read_csv(tables / "video_audit.csv") if row["delivery"] == "12"}
    rows = []
    for frame in (205, 210, 215):
        left = descriptors(clips["iphone15"], frame, (700, 420, 1030, 1080))
        right = descriptors(clips["iphone17"], frame, (740, 310, 1030, 1080))
        for ratio in (.72, .80):
            total, static = mutual_count(left, right, ratio)
            rows.append({"delivery": 12, "nominal_frame_index": frame,
                         "sift_ratio_threshold": ratio, "all_matches": total,
                         "static_candidates_before_verification": static})
    write_csv(tables, "delivery_12_stereo_feasibility", rows)
    print("Static candidate counts:", [row["static_candidates_before_verification"] for row in rows])


if __name__ == "__main__":
    main()
