import argparse
import csv
import json
import math
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from alignment import align
from audit import AXES, POSITION, run, write_csv
from video_validation import verified_annotation


def contiguous(time, gap):
    return np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) > gap) + 1)


def impacts(time, axes, cfg):
    mag = np.linalg.norm(axes, axis=1)
    residual = np.zeros(len(time))
    candidates = []
    for segment in contiguous(time, cfg["gap_ms"]):
        if len(segment) < 7:
            continue
        clock, signal = time[segment], mag[segment]
        half = cfg["baseline_ms"] / 2
        left = np.searchsorted(clock, clock - half)
        right = np.searchsorted(clock, clock + half, side="right")
        baseline = np.array([np.median(signal[a:b]) for a, b in zip(left, right)])
        excess = signal - baseline
        residual[segment] = excess
        mad = np.median(np.abs(excess - np.median(excess)))
        threshold = max(cfg["min_excess"], cfg["mad_multiplier"] * 1.4826 * mad)
        peaks = segment[excess >= threshold]
        if len(peaks) == 0:
            continue
        groups = np.split(peaks, np.flatnonzero(np.diff(time[peaks]) > cfg["merge_ms"]) + 1)
        for group in groups:
            peak = group[np.argmax(residual[group])]
            window = segment[(time[segment] >= time[group[0]] - cfg["event_padding_ms"]) &
                             (time[segment] <= time[group[-1]] + cfg["event_padding_ms"])]
            candidates.append((peak, group, window, segment, threshold))
    return mag, residual, candidates


def fit_segment(time, xyz):
    matrix = np.column_stack((time, np.ones(len(time))))
    coeff = np.linalg.lstsq(matrix, xyz, rcond=None)[0]
    error = np.sqrt(np.mean(np.sum((xyz - matrix @ coeff) ** 2, axis=1)))
    return coeff, float(error)


def trajectory(time, xyz, valid, widths, guard, minimum, error):
    results = []
    for width in widths:
        pre = valid & (time < -guard) & (time >= -width)
        post = valid & (time > guard) & (time <= width)
        if min(pre.sum(), post.sum()) < minimum:
            continue
        before, err_before = fit_segment(time[pre] / 1000, xyz[pre])
        after, err_after = fit_segment(time[post] / 1000, xyz[post])
        a, b = before[0], after[0]
        speed_a, speed_b = np.linalg.norm(a), np.linalg.norm(b)
        product = speed_a * speed_b
        angle = math.degrees(math.acos(np.clip(a @ b / product, -1, 1))) if product else None
        extrap = time[post, None] / 1000 * a + before[1]
        deviation = float(np.median(np.linalg.norm(xyz[post] - extrap, axis=1)))
        results.append(({"fit_window_ms": width, "pre_points": int(pre.sum()),
                         "post_points": int(post.sum()), "pre_rms_m": err_before,
                         "post_rms_m": err_after, "pre_velocity_m_s": json.dumps(a.tolist()),
                         "post_velocity_m_s": json.dumps(b.tolist()), "pre_speed_m_s": speed_a,
                         "post_speed_m_s": speed_b, "speed_change_m_s": speed_b - speed_a,
                         "velocity_change_m_s": np.linalg.norm(b - a), "direction_change_deg": angle,
                         "extrapolation_deviation_m": deviation,
                         "above_noise_heuristic": deviation > max(2 * error, 2 * (err_before + err_after))},
                        before, after))
    supported = len(results) == len(widths) and all(row[0]["above_noise_heuristic"] for row in results)
    if supported:
        changes = [after[0] - before[0] for _, before, after in results]
        supported = all(change @ changes[0] >= 0.7 * np.linalg.norm(change) * np.linalg.norm(changes[0])
                        and 0.5 <= np.linalg.norm(change) / max(np.linalg.norm(changes[0]), 1e-9) <= 2
                        for change in changes[1:])
    return results, "supported_heuristic" if supported else "unstable_or_insufficient"


def classify_decision(contact, would_hit, poor_quality):
    if poor_quality or would_hit is None:
        return "INCONCLUSIVE"
    if contact == "BAT_FIRST":
        return "NOT_LBW_ON_CONTACT_ORDER"
    if contact == "PAD_FIRST":
        return "LBW_CANDIDATE" if would_hit else "NOT_LBW_ON_TRAJECTORY"
    return "INCONCLUSIVE_CONTACT" if would_hit else "INCONCLUSIVE"


def plots(examples, directory):
    if not examples:
        return
    directory.mkdir(parents=True, exist_ok=True)
    figure, panels = plt.subplots(math.ceil(len(examples) / 2), 2, squeeze=False, figsize=(12, 15))
    for panel, (row, t, axes, mag, _, _) in zip(panels.flat, examples):
        panel.plot(t, axes, alpha=.65, label=AXES)
        panel.plot(t, mag, color="black", lw=1, label="Magnitude")
        panel.axvspan(row["group_start_ms"], row["group_end_ms"], alpha=.25, color="orange")
        panel.axvline(0, color="orange", linestyle=":")
        panel.set_title(f"Delivery {row['delivery']} | event {row['event_id']} | {row['nearest_marker']}"
                        + (" | rail" if row["clipping_flag"] else ""))
        panel.set(xlabel="Time from candidate (ms)", ylabel="Recorded acceleration")
    panels.flat[0].legend(loc="best", fontsize=7)
    figure.tight_layout()
    figure.savefig(directory / "accel_event_examples.png")
    plt.close(figure)

    examples = [example for example in examples if example[-1]][:4]
    if examples:
        figure = plt.figure(figsize=(13, 10))
        for i, (row, t, _, _, xyz, fits) in enumerate(examples, 1):
            panel = figure.add_subplot(2, 2, i, projection="3d")
            mask = np.isfinite(xyz).all(axis=1)
            panel.scatter(*xyz[mask].T, s=10)
            info, before, after = fits[-1]
            for coeff, side, color in ((before, -1, "green"), (after, 1, "red")):
                span = np.array([0, side * info["fit_window_ms"] / 1000])
                endpoints = coeff[1] + span[:, None] * coeff[0]
                panel.plot(*endpoints.T, color=color)
                panel.quiver(*coeff[1], *(0.03 * coeff[0]), color=color)
            panel.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
                      title=f"Delivery {row['delivery']} | event {row['event_id']}")
        figure.tight_layout()
        figure.savefig(directory / "trajectory_before_after_examples.png")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arc-json", help="JSON list of Arc results keyed by delivery_id")
    parser.add_argument("--skip-video", action="store_true", help="Reuse the existing annotations CSV")
    parser.add_argument("--delivery", type=int, help="Put this delivery first in the plot gallery")
    args = parser.parse_args()
    cfg, database, tables, deliveries, streams, videos, quality = run()
    (tables.parent / "runtime.json").write_text(
        json.dumps({"numpy": np.__version__, "matplotlib": matplotlib.__version__,
                    "configuration": cfg}, indent=2) + "\n", encoding="utf-8")
    annotations = tables.parent / "annotations.csv"
    if not args.skip_video:
        _, annotations = align(database, tables, videos, quality, tables.parent / "video_review")
    video_annotations = tables / "video_annotations.csv"
    if video_annotations.is_file():
        annotations = video_annotations
    with annotations.open(newline="", encoding="utf-8-sig") as file:
        labels = {int(row["delivery"]): row for row in csv.DictReader(file)}
    predictions = {}
    if args.arc_json:
        with open(args.arc_json, encoding="utf-8-sig") as file:
            for value in json.load(file):
                key = value["delivery_id"]
                if key in predictions or type(value.get("would_hit_stumps")) is not bool:
                    parser.error("Arc inputs need unique delivery IDs and boolean would_hit_stumps")
                predictions[key] = value
    audit = {row["delivery"]: row for row in quality}
    metadata = {row["delivery"]: row for row in deliveries}
    candidates, trajectory_rows, features, decisions, gallery = [], [], [], [], []
    candidate_counts = Counter()
    usable_counts = Counter()
    for (delivery, tag), raw in streams.items():
        rows = sorted(raw, key=lambda row: (row["t_ms"], row["idx"]))
        # Collapse exact timestamp ties by greatest recorded magnitude, then lowest idx.
        grouped = {}
        for row in rows:
            if all(row[key] is not None for key in AXES):
                old = grouped.get(row["t_ms"])
                if old is None or math.hypot(*(row[key] for key in AXES)) > math.hypot(*(old[key] for key in AXES)):
                    grouped[row["t_ms"]] = row
        rows = list(grouped.values())
        if not rows:
            continue
        origin = rows[0]["t_ms"]
        time = np.array([row["t_ms"] - origin for row in rows])
        axes = np.array([[row[key] for key in AXES] for row in rows])
        xyz = np.array([[row[key] for key in POSITION] for row in rows], dtype=float)
        valid = np.isfinite(xyz).all(axis=1) & np.array([row["is_valid_location"] == 1 for row in rows])
        mag, residual, found = impacts(time, axes, cfg)
        # Exclude sub-millisecond intervals from jerk, where clock quantisation dominates.
        dt = np.diff(time)
        jerk = np.divide(np.linalg.norm(np.diff(axes, axis=0), axis=1), dt / 1000,
                         out=np.full(len(dt), np.nan), where=(dt >= 1) & (dt <= cfg["gap_ms"]))
        markers = [(event["type"], next(iter(points)))
                   for event in json.loads(metadata[delivery]["events"] or "[]")
                   if (points := [r["t_ms"] for r in raw if r["idx"] == event["point"]])]
        for event_id, (peak, group, window, segment, threshold) in enumerate(found, 1):
            relative = time - time[peak]
            event_time = rows[peak]["t_ms"]
            nearest, marker_time = min(markers, key=lambda p: abs(event_time - p[1]), default=("none", event_time))
            clipping = bool((np.abs(axes[window]) >= cfg["clip_level"]).any())
            window_jerk = jerk[window[0]:window[-1]]
            pre_baseline = mag[window[window < group[0]]]
            post_baseline = mag[window[window > group[-1]]]
            axis_peaks = np.max(np.abs(axes[window]), axis=0)
            norm = np.linalg.norm(axis_peaks)
            idx = {"delivery": delivery, "tag": tag, "event_id": event_id, "event_time_ms": event_time}
            item = {**idx, "peak_idx": rows[peak]["idx"],
                    "window_first_idx": rows[window[0]]["idx"], "window_last_idx": rows[window[-1]]["idx"],
                    "group_start_ms": relative[group[0]], "group_end_ms": relative[group[-1]],
                    "event_duration_ms": float(np.diff(time)[group[:-1]][np.diff(group) == 1].sum()),
                    "nearest_marker": nearest, "marker_offset_ms": event_time - marker_time,
                    "contact_offset_ms": (event_time - audit[delivery]["contact_t_ms"]
                                          if audit[delivery]["contact_t_ms"] is not None else None),
                    "accel_peak": mag[peak], "window_peak": mag[window].max(),
                    "accel_median": np.median(mag[window]), "accel_rms": np.sqrt(np.mean(mag[window] ** 2)),
                    "jerk_peak_per_s": np.nanmax(window_jerk) if np.isfinite(window_jerk).any() else None,
                    "impulse_proxy": np.trapezoid(np.maximum(0, residual[window]), time[window] / 1000),
                    "pre_baseline_median": np.median(pre_baseline) if len(pre_baseline) else None,
                    "post_baseline_median": np.median(post_baseline) if len(post_baseline) else None,
                    "threshold": threshold, "clipping_flag": clipping, "window_samples": len(window),
                    **{f"{axis}_peak_absolute": value for axis, value in zip(AXES, axis_peaks)},
                    **{f"{axis}_peak_ratio": value / norm for axis, value in zip(AXES, axis_peaks)},
                    "position_valid_fraction": float(valid[window].mean())}
            candidates.append(item)
            candidate_counts[delivery] += 1
            usable_counts[delivery] += not clipping and len(window) >= 5
            fits, status = trajectory(relative[segment], xyz[segment], valid[segment],
                                      cfg["fit_widths_ms"], cfg["fit_guard_ms"],
                                      cfg["fit_minimum_points"], cfg["position_error_m"])
            for result, *_ in fits:
                trajectory_rows.append({**idx, **result, "trajectory_status": status})
            if not fits:
                trajectory_rows.append({**idx, "trajectory_status": status})
            label = labels.get(delivery, {})
            first = label.get("first_contact_ms")
            time_match = (verified_annotation(label) and first and
                          abs(event_time - float(first)) <= 25)
            features.append({**item, **(fits[-1][0] if fits else {}), "trajectory_status": status,
                             "session_type": metadata[delivery]["session_type"],
                             "incoming_speed_mph": metadata[delivery]["speed_mph"],
                             "ground_truth_label": (label.get("label") if label.get("label") in
                                                    {"AMBIGUOUS", "UNAVAILABLE"} or
                                                    time_match
                                                    else None),
                             "label_source": label.get("label_source"),
                             "label_confidence": label.get("label_confidence")})
            display = segment[np.abs(relative[segment]) <= 130]
            gallery.append((item, relative[display], axes[display], mag[display], xyz[display], fits))
    for delivery, row in metadata.items():
        prediction = predictions.get(row["delivery_id"], {})
        count = candidate_counts[delivery]
        usable = usable_counts[delivery]
        decisions.append({"delivery": delivery, "delivery_id": row["delivery_id"],
                          "impact_baseline": ("IMPACT_DETECTED" if usable else
                                              "IMPACT_UNCERTAIN" if count else "NO_IMPACT_EVIDENCE"),
                          "candidate_count": count, "contact_class": "UNCERTAIN",
                          "reason": "Contact order has no validated classifier",
                          "would_hit_stumps": prediction.get("would_hit_stumps"),
                          "trajectory_confidence": prediction.get("trajectory_confidence"),
                          "decision": classify_decision("UNCERTAIN", prediction.get("would_hit_stumps"),
                                                        not usable)})
    for name, data in (("impact_candidates", candidates), ("trajectory_features", trajectory_rows),
                       ("event_features", features), ("decisions", decisions)):
        write_csv(tables, name, data)
    gallery.sort(key=lambda ex: (ex[0]["delivery"] != args.delivery,
                                abs(ex[0]["marker_offset_ms"])))
    examples = []
    for subset in (gallery,) if args.delivery is None else (
        [ex for ex in gallery if ex[0]["delivery"] == args.delivery], gallery
    ):
        for ex in subset:
            key = (ex[0]["delivery"], ex[0]["nearest_marker"])
            if len(examples) < 10 and all((old[0]["delivery"], old[0]["nearest_marker"]) != key
                                           for old in examples):
                examples.append(ex)
    plots(examples, tables.parent / "figures")
    print(f"{len(candidates)} candidate windows, {len(candidate_counts)} deliveries with candidates")


if __name__ == "__main__":
    main()
