"""Compare local Arc line fits and a linear Kalman filter on historical positions."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from audit import ROOT, write_csv
from prototype import contiguous, fit_segment


FORECAST_ORIGINS_MS = (-45, -30)
HORIZONS_MS = (5, 10, 20)
TARGET_TOLERANCE_MS = 4
NOISE_RATIOS = (0, 100, 1_000, 10_000, 100_000, 1_000_000)
INJECTED_JUMP = np.array([6.0, 8.0, 0.0])
INJECTION_OFFSETS_MS = (-15, 0, 15)


def load_windows(config):
    path = (ROOT / config["database"]).resolve(strict=True)
    query = """
        SELECT d.delivery, d.session_id, c.t_ms, b.t_ms, s.t_ms, s.x, s.y, s.z
        FROM deliveries d
        JOIN samples c ON c.delivery = d.delivery AND c.idx = d.contact_index
        LEFT JOIN samples b ON b.delivery = d.delivery AND b.idx = d.bounce_index
        JOIN samples s ON s.delivery = d.delivery AND s.tag = c.tag
        WHERE s.is_valid_location = 1 AND s.t_ms BETWEEN c.t_ms - ? AND c.t_ms + ?
        ORDER BY d.delivery, s.t_ms, s.idx
    """
    width = max(config["fit_widths_ms"])
    deliveries = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        count = db.execute("SELECT count(*) FROM deliveries").fetchone()[0]
        for delivery, session, marker, bounce, time, *xyz in db.execute(
                query, (width - min(FORECAST_ORIGINS_MS), width)):
            if not all(value is not None and np.isfinite(value) for value in xyz):
                continue
            _, _, points = deliveries.setdefault(
                delivery, (session, None if bounce is None else bounce - marker, {}))
            points.setdefault(time - marker, xyz)
    windows = {}
    for delivery, (session, bounce, points) in deliveries.items():
        time = np.array(list(points))
        xyz = np.array(list(points.values()))
        segment = next((s for s in contiguous(time, config["gap_ms"])
                        if time[s[0]] <= 0 <= time[s[-1]]), None)
        if segment is not None:
            windows[delivery] = (session, bounce, time[segment], xyz[segment])
    return count, windows


def kalman_state(t, xyz, ratio, minimum):
    """Return position and velocity at the last sample, with time in seconds.

    Normalise measurement variance to one. Only the process-to-measurement
    noise ratio affects the state estimate. Axes share the same scalar gain.
    """
    initial = t[:minimum] - t[minimum - 1]
    coeff, _ = fit_segment(initial, xyz[:minimum])
    state = coeff[::-1].copy()
    design = np.column_stack((np.ones(minimum), initial))
    covariance = np.linalg.inv(design.T @ design)
    for index in range(minimum, len(t)):
        dt = t[index] - t[index - 1]
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        process = ratio * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process
        gain = covariance[:, 0] / (covariance[0, 0] + 1)
        state += np.outer(gain, xyz[index] - state[0])
        update = np.eye(2)
        update[:, 0] -= gain
        covariance = update @ covariance @ update.T + np.outer(gain, gain)
    return state


def forecast_rows(windows, config):
    short, long = config["fit_widths_ms"]
    minimum = config["fit_minimum_points"]
    guard = config["fit_guard_ms"]
    for delivery, (session, bounce, time, xyz) in windows.items():
        if bounce is None or bounce >= -guard:
            continue
        for origin in FORECAST_ORIGINS_MS:
            eligible = (time > bounce + guard) & (time <= origin)
            masks = [eligible & (time >= origin - width) for width in (short, long)]
            if masks[0].sum() < minimum:
                continue
            fits = [fit_segment((time[mask] - origin) / 1000, xyz[mask])[0] for mask in masks]
            long_time, long_xyz = time[masks[1]] / 1000, xyz[masks[1]]
            states = {ratio: kalman_state(long_time, long_xyz, ratio, minimum) for ratio in NOISE_RATIOS}
            for horizon in HORIZONS_MS:
                target = origin + horizon
                choices = np.flatnonzero((time > origin) & (time < -guard) &
                                         (abs(time - target) <= TARGET_TOLERANCE_MS))
                if choices.size == 0:
                    continue
                index = choices[np.argmin(abs(time[choices] - target))]
                dt = (time[index] - long_time[-1] * 1000) / 1000
                errors = [np.linalg.norm(xyz[index] - (fit[0] * (time[index] - origin) / 1000 + fit[1]))
                          for fit in fits]
                yield dict(delivery=delivery, session=session, origin_ms=origin, horizon_ms=horizon,
                           actual_lead_ms=dt * 1000, ols_45_m=errors[0], ols_75_m=errors[1],
                           kalman={ratio: np.linalg.norm(xyz[index] - (state[0] + dt * state[1]))
                                   for ratio, state in states.items()})


def mean_delivery_loss(rows, ratio):
    losses = {}
    for row in rows:
        losses.setdefault(row["delivery"], []).append(row["kalman"][ratio] ** 2)
    return float(np.mean([np.mean(values) for values in losses.values()]))


def evaluate_forecasts(rows):
    if not rows or len({row["session"] for row in rows}) < 2:
        raise ValueError("The forecast benchmark needs eligible data from at least two sessions.")
    sessions = sorted({row["session"] for row in rows})
    choices = {}
    for session in sessions:
        training = [row for row in rows if row["session"] != session]
        losses = {ratio: mean_delivery_loss(training, ratio) for ratio in NOISE_RATIOS}
        positive = [ratio for ratio in NOISE_RATIOS if ratio > 0]
        choices[session] = dict(selected_ratio=min(positive, key=losses.get),
                                training_delivery_mse_m2=losses)
    for row in rows:
        # Zero process noise is the algebraic control for the existing line fit.
        if not np.isclose(row["kalman"][0], row["ols_75_m"], atol=1e-10):
            raise RuntimeError("Zero-process-noise Kalman and same-window OLS disagree.")
        row["kalman_ratio"] = choices[row["session"]]["selected_ratio"]
        row["kalman_75_m"] = row["kalman"].pop(row["kalman_ratio"])
        del row["kalman"]
    return choices


def marker_jumps(time, xyz, pre, post, ratio, minimum):
    pre_t, post_t = time[pre] / 1000, time[post] / 1000
    pre_xyz, post_xyz = xyz[pre], xyz[post]
    fit_pre = fit_segment(pre_t, pre_xyz)[0][0]
    fit_post = fit_segment(post_t, post_xyz)[0][0]
    kf_pre = kalman_state(pre_t, pre_xyz, ratio, minimum)[1]
    kf_post = kalman_state(post_t, post_xyz, ratio, minimum)[1]
    continuous = kalman_state(time[pre | post] / 1000, xyz[pre | post], ratio, minimum)[1]
    return {"ols_split": fit_post - fit_pre, "kalman_split": kf_post - kf_pre,
            "kalman_continuous": continuous - kf_pre}


def impact_rows(windows, choices, config):
    guard = config["fit_guard_ms"]
    minimum = config["fit_minimum_points"]
    for delivery, (session, bounce, time, xyz) in windows.items():
        if session not in choices or bounce is None or bounce >= -guard:
            continue
        ratio = choices[session]["selected_ratio"]
        for width in config["fit_widths_ms"]:
            pre = (time >= -width) & (time < -guard) & (time > bounce + guard)
            post = (time <= width) & (time > guard)
            if min(pre.sum(), post.sum()) < minimum:
                continue
            observed = marker_jumps(time, xyz, pre, post, ratio, minimum)
            for offset in INJECTION_OFFSETS_MS:
                injected = xyz + np.maximum(time[:, None] - offset, 0) / 1000 * INJECTED_JUMP
                recovery = marker_jumps(time, injected, pre, post, ratio, minimum)
                for name, observed_jump in observed.items():
                    response = recovery[name] - observed_jump
                    yield dict(delivery=delivery, session=session, window_ms=width, method=name,
                               kalman_ratio=ratio, injection_offset_ms=offset, post_endpoint_ms=time[post][-1],
                               observed_jump_m_s=np.linalg.norm(observed_jump),
                               injected_jump_recovered_fraction=response @ INJECTED_JUMP / (INJECTED_JUMP @ INJECTED_JUMP),
                               injected_jump_vector_error_m_s=np.linalg.norm(response - INJECTED_JUMP))


def forecast_summary(rows):
    methods = ("ols_45_m", "ols_75_m", "kalman_75_m")
    return dict(deliveries=len({row["delivery"] for row in rows}), targets=len(rows),
                median_actual_lead_ms=float(np.median([row["actual_lead_ms"] for row in rows])),
                methods={method: dict(rmse_m=float(np.sqrt(np.mean([r[method] ** 2 for r in rows]))),
                                      median_m=float(np.median([r[method] for r in rows]))) for method in methods},
                kalman_beats_ols_75=int(sum(r["kalman_75_m"] < r["ols_75_m"] for r in rows)))


def impact_summary(rows):
    methods = {}
    for method in sorted({row["method"] for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        methods[method] = dict(
            deliveries=len(selected),
            median_post_endpoint_ms=float(np.median([r["post_endpoint_ms"] for r in selected])),
            median_observed_jump_m_s=float(np.median([r["observed_jump_m_s"] for r in selected])),
            injected_recovery_percentiles=np.percentile(
                [r["injected_jump_recovered_fraction"] for r in selected], [25, 50, 75]).tolist(),
            median_injected_vector_error_m_s=float(np.median([r["injected_jump_vector_error_m_s"] for r in selected])))
    return methods


def plot_summary(summary, path):
    fig, (forecast, impact) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    colors = ("#526175", "#16697a", "#bc531b")
    horizons = [int(horizon) for horizon in summary["forecast_by_horizon"]]
    for key, label, color in zip(("ols_45_m", "ols_75_m", "kalman_75_m"),
                                 ("45 ms line fit", "75 ms line fit", "75 ms Kalman"), colors):
        values = [summary["forecast_by_horizon"][h]["methods"][key]["rmse_m"] * 100 for h in horizons]
        forecast.plot(horizons, values, marker="o", label=label, color=color)
    forecast.set(title="Pre-contact position prediction", xlabel="Nominal forecast horizon (ms)",
                 ylabel="3D RMSE against Arc samples (cm)", xticks=horizons)
    forecast.legend(frameon=False, fontsize=8)
    widths = list(summary["impact_by_window"])
    for offset, method, label, color in zip((-0.24, 0, 0.24),
            ("ols_split", "kalman_split", "kalman_continuous"),
            ("Split line fit", "Kalman reset at marker", "Continuous Kalman"), colors):
        values = np.array([summary["impact_by_window"][w][method]["injected_recovery_percentiles"]
                           for w in widths]) * 100
        q1, median, q3 = values.T
        impact.bar(np.arange(len(widths)) + offset, median, 0.23, label=label, color=color,
                   yerr=[median - q1, q3 - median], capsize=3)
    impact.set(title="Recovery of an injected velocity jump", xlabel="Fit window on each side (ms)",
               ylabel="Recovered jump (%), median and IQR", xticks=range(len(widths)), xticklabels=widths,
               ylim=(0, 126))
    impact.legend(frameon=False, fontsize=8)
    for axis in (forecast, impact):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e5e7eb", zorder=0)
        axis.set_axisbelow(True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    count, windows = load_windows(config)
    forecasts = list(forecast_rows(windows, config))
    choices = evaluate_forecasts(forecasts)
    impacts = list(impact_rows(windows, choices, config))
    summary = dict(snapshot_deliveries=count, marker_windows=len(windows), noise_selection=choices,
                   forecast=forecast_summary(forecasts),
                   forecast_by_horizon={h: forecast_summary([r for r in forecasts if r["horizon_ms"] == h])
                                        for h in HORIZONS_MS},
                   forecast_by_session={s: forecast_summary([r for r in forecasts if r["session"] == s])
                                        for s in choices},
                   impact_by_window={w: impact_summary([r for r in impacts if r["window_ms"] == w
                                                       and r["injection_offset_ms"] == 0])
                                     for w in config["fit_widths_ms"]},
                   impact_75ms_by_injection_offset={
                       offset: impact_summary([r for r in impacts if r["window_ms"] == 75
                                               and r["injection_offset_ms"] == offset])
                       for offset in INJECTION_OFFSETS_MS})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "kalman_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir, "kalman_forecasts", forecasts)
    write_csv(args.output_dir, "kalman_impacts", impacts)
    plot_summary(summary, args.output_dir / "kalman_comparison.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
