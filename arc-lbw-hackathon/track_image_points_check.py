"""Synthetic optical-flow direction and error-gate check."""
import cv2
import numpy as np

from track_image_points import track_pair


def main():
    rng = np.random.default_rng(4)
    base = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0.8)
    shift = np.float32([[1, 0, 4], [0, 1, 3]])
    moved = cv2.warpAffine(base, shift, (320, 240), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    seeds = [[80, 80], [160, 120], [245, 170]]
    result = track_pair(base, moved, seeds, max_fb_error_px=0.5, max_lk_error=80)
    assert all(row["status"] == "tracked" for row in result), result
    for seed, tracked in zip(seeds, result, strict=True):
        assert np.allclose(tracked["pixel"], [seed[0] + 4, seed[1] + 3], atol=0.5), tracked
        assert tracked["fb_error_px"] <= 0.5
    strict = track_pair(base, moved, seeds, max_fb_error_px=1e-6, max_lk_error=80)
    assert any(row["status"] != "tracked" for row in strict)
    print("PASS: seeded optical flow and forward/backward quality gating")


if __name__ == "__main__":
    main()
