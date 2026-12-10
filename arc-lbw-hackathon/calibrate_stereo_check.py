"""Synthetic pinhole calibration check from varied paired board poses."""
import cv2
import numpy as np

from calibrate_stereo import calibrate


def main():
    k1 = np.array([[900, 0, 640], [0, 910, 360], [0, 0, 1]], dtype=float)
    k2 = np.array([[920, 0, 638], [0, 905, 358], [0, 0, 1]], dtype=float)
    distortion = np.zeros(5)
    points = np.array([[x * .04, y * .04, 0] for y in range(6) for x in range(8)], dtype=np.float32)
    captures = []
    for i in range(9):
        rvec = np.array([.04 * (i - 4), -.035 * (i % 5 - 2), .02 * (i % 4 - 1)])
        tvec = np.array([-.13 + .025 * (i % 6), -.10 + .018 * (i % 4), 1.5 + .12 * i])
        left, _ = cv2.projectPoints(points, rvec, tvec, k1, distortion)
        right_t = tvec + np.array([-.2, 0, 0])
        right, _ = cv2.projectPoints(points, rvec, right_t, k2, distortion)
        captures.append({"object_points_m": points.tolist(),
                         "camera1_pixels": left.reshape(-1, 2).tolist(),
                         "camera2_pixels": right.reshape(-1, 2).tolist()})
    result = calibrate({"image_size_px": [1280, 720], "captures": captures})
    assert result["coordinate_frame"] == "camera1_metric"
    assert np.asarray(result["projection_matrices"]).shape == (2, 3, 4)
    assert abs(result["camera2_translation_from_camera1_m"][0] + .2) < .01
    assert result["stereo_rms_px"] < .2
    assert result["held_out_metric_validation"] is False
    print("PASS: stereo camera fit, shared metric frame and held-out validation warning")


if __name__ == "__main__":
    main()
