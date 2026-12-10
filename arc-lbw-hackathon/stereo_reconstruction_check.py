"""Synthetic checks for stereo metric calibration and uncertainty propagation."""
import numpy as np

from stereo_reconstruction import pixel, reconstruct


def main():
    cameras = [np.array([[1000, 0, 0, 0], [0, 1000, 0, 0], [0, 0, 1, 0]], dtype=float),
               np.array([[1000, 0, 0, -200], [0, 1000, 0, 0], [0, 0, 1, 0]], dtype=float)]
    known = [[0.1, 0.1, 2.0], [0.3, 0.2, 2.5], [-0.2, 0.4, 3.0], [0.0, -0.2, 2.2]]
    references = [{"name": f"control-{i}", "xyz_m": p,
                   "pixels": [pixel(camera, p).tolist() for camera in cameras]}
                  for i, p in enumerate(known)]
    ball = [0.15, 0.08, 2.4]
    observations = [pixel(camera, ball).tolist() for camera in cameras]
    spec = {"delivery": 999, "coordinate_frame": "synthetic_metric", "projection_matrices": [c.tolist() for c in cameras],
            "max_reprojection_px": 0.1, "max_reference_error_m": 0.001,
            "max_frame_skew_ms": 2, "min_ray_angle_deg": 1,
            "uncertainty_bounds": {"pixel_error_bound_px": 0.25,
                                   "camera_error_bound_m": 0.002,
                                   "max_landmark_speed_m_s": 30},
            "held_out_reference_points": references,
            "frame_pairs": [{"frame_indices": [10, 10], "aligned_times_ms": [40, 40],
                             "alignment_uncertainty_ms": 0.2,
                             "landmarks": {"ball": observations}}]}
    result = reconstruct(spec)
    assert result["calibration_passed"], result
    item = result["frame_pairs"][0]["landmarks"]["ball"]
    assert item["status"] == "reconstructed", item
    assert np.allclose(item["xyz_m"], ball, atol=1e-8)
    assert item["xyz_error_bound_m"] > 0.002
    assert item["error_components_m"]["asynchronous_motion_bound"] == 0.006
    blocked = {**spec, "uncertainty_bounds": {"pixel_error_bound_px": 0.25,
                                                 "camera_error_bound_m": 0.002}}
    unbounded = reconstruct(blocked)
    assert not unbounded["uncertainty_inputs_complete"]
    assert unbounded["frame_pairs"][0]["landmarks"]["ball"]["xyz_error_bound_m"] is None
    print("PASS: stereo triangulation, held-out calibration, pixel/camera/timing error propagation")


if __name__ == "__main__":
    main()
