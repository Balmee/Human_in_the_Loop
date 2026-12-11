"""Compare PELT change points with Arc's acceleration detector and DSCM."""

import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import sqlite3
from contextlib import closing

import numpy as np

from audit import ROOT, write_csv
from directional_sequential_collision import detect_candidate_events
from prototype import contiguous, impacts, plt


WINDOW_MS = 100
SCORE_MS = 50
MATCH_MS = 6
MIN_SEGMENT = 3
PENALTIES_M2 = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.48, 0.64, 0.96, 1.28)
SPACINGS_MS = (10, 15, 20, 25, 30, 40)
BASELINES = ("acceleration", "dscm", "acceleration_10ms", "dscm_10ms")
METHODS = ("pelt", *BASELINES)


def line_costs(time, xyz):
    """Sum of squared residuals for independent 3D lines on the actual clock."""
    time = (time - time[0]) / 1000
    xyz = xyz - xyz[0]
    features = np.column_stack((time, time**2, xyz, xyz * time[:, None], (xyz**2).sum(axis=1)))
    sums = np.vstack((np.zeros(features.shape[1]), np.cumsum(features, axis=0)))
    costs = np.full((len(time) + 1, len(time) + 1), np.inf)
    for stop in range(MIN_SEGMENT, len(time) + 1):
        starts = np.arange(stop - MIN_SEGMENT + 1)
        n = (stop - starts)[:, None]
        stats = sums[stop] - sums[starts]
        centered_xyz = stats[:, 8] - (stats[:, 2:5] ** 2 / n).sum(axis=1)
        centered_time = stats[:, 1] - stats[:, 0] ** 2 / n[:, 0]
        cross = stats[:, 5:8] - stats[:, :1] * stats[:, 2:5] / n
        costs[starts, stop] = np.maximum(centered_xyz - (cross**2).sum(axis=1) / centered_time, 0)
    return costs


def changepoints(cost, penalty, prune=True):
    """PELT with delayed pruning for the minimum segment length constraint."""
    n = len(cost) - 1
    objective = np.full(n + 1, np.inf)
    objective[0] = -penalty
    previous = np.zeros(n + 1, dtype=int)
    expires = np.full(n + 1, n + 1)
    active = np.array([], dtype=int)
    for end in range(MIN_SEGMENT, n + 1):
        active = active[expires[active] > end]
        new = end - MIN_SEGMENT
        if np.isfinite(objective[new]):
            active = np.append(active, new)
        scores = objective[active] + cost[active, end]
        best = scores.argmin()
        objective[end] = scores[best] + penalty
        previous[end] = active[best]
        if prune:
            # For RSS, splitting cannot increase the cost. The replacement
            # start is eligible only once another full segment can follow it.
            dominated = active[scores > objective[end] + 1e-10]
            expires[dominated] = np.minimum(expires[dominated], end + MIN_SEGMENT)
    boundaries = []
    while previous[n] > 0:
        n = previous[n]
        boundaries.append(n)
    return boundaries[::-1]


def time_gate(times):
    return [float(t) for t in times if abs(t) <= SCORE_MS]


def pelt_candidates(trace, gap_ms, penalties):
    # Both position methods pool duplicate position times by coordinate median.
    inside = (abs(trace[:, 0]) <= WINDOW_MS) & (trace[:, 7] == 1)
    time, groups = np.unique(trace[inside, 0], return_inverse=True)
    xyz = np.array([np.median(trace[inside, 1:4][groups == i], axis=0) for i in range(len(time))])
    detections = {penalty: [] for penalty in penalties}
    for span in contiguous(time, gap_ms):
        if len(span) < 2 * MIN_SEGMENT:
            continue
        t = time[span]
        cost = line_costs(t, xyz[span])
        for penalty in penalties:
            boundaries = changepoints(cost, penalty)
            if boundaries != changepoints(cost, penalty, prune=False):
                raise RuntimeError("Pruned PELT disagrees with the unpruned optimum.")
            detections[penalty].extend(time_gate([(t[i - 1] + t[i]) / 2 for i in boundaries]))
    return detections


def baseline_candidates(trace, config):
    # The acceleration prototype keeps the largest magnitude at each clock tick.
    times = trace[:, 0]
    axes = trace[:, 4:7]
    magnitude = np.linalg.norm(axes, axis=1)
    order = np.lexsort((-magnitude, times))
    clock, first = np.unique(times[order], return_index=True)
    axes = axes[order[first]]
    samples = [{"t_ms": row[0], "xyz_m": row[1:4].tolist()}
               for row in trace if abs(row[0]) <= WINDOW_MS and row[7] == 1]
    result = {}
    for merge, suffix in ((config["merge_ms"], ""), (10, "_10ms")):
        _, _, peaks = impacts(clock, axes, {**config, "merge_ms": merge})
        result[f"acceleration{suffix}"] = time_gate([clock[p[0]] for p in peaks])
        screen = detect_candidate_events(samples, merge_ms=merge)
        result[f"dscm{suffix}"] = time_gate([e["time_ms"] for e in screen["candidate_events"]
                                             if e["supported_above_position_error"]])
    return result


def load_deliveries(config):
    path = (ROOT / config["database"]).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT d.delivery, d.session_id, r.t_ms, b.t_ms, c.t_ms,
                s.t_ms, s.x, s.y, s.z, s.ax, s.ay, s.az, s.is_valid_location
            FROM deliveries d
            LEFT JOIN samples r ON r.delivery=d.delivery AND r.idx=d.release_index
            LEFT JOIN samples b ON b.delivery=d.delivery AND b.idx=d.bounce_index
            LEFT JOIN samples c ON c.delivery=d.delivery AND c.idx=d.contact_index
            JOIN samples s ON s.delivery=d.delivery
            ORDER BY d.delivery, s.t_ms, s.idx
        """)
        grouped = {}
        for delivery, session, release, bounce, contact, *sample in rows:
            grouped.setdefault(delivery, (session, release, bounce, contact, []))[-1].append(sample)
    return grouped


def clean_flight(trace, release, bounce, gap_ms):
    if release is None or bounce is None:
        return None
    center = bounce - 130
    t = trace[:, 0] - center
    flight = trace[(abs(t) <= WINDOW_MS) & (trace[:, 0] > release + 80)].copy()
    flight[:, 0] -= center
    if (len(flight) < 2 * MIN_SEGMENT or flight[0, 0] > -85 or flight[-1, 0] < 85
            or np.diff(flight[:, 0]).max() > gap_ms):
        return None
    return flight


def seeded_flights(flight):
    """Retain clock, raw position noise and acceleration background of clean flight."""
    first = np.array([0.0, 10.0, 0.0])
    scenarios = [("control", 0, (), ()), ("single", 0, (0,), (first,))]
    for spacing in SPACINGS_MS:
        truth = (-spacing / 2, spacing / 2)
        scenarios.append(("turn", spacing, truth, (first, np.array([0.0, 0.0, 10.0]))))
        scenarios.append(("reversal", spacing, truth, (first, -first)))
    for scenario, spacing, truth, kicks in scenarios:
        trace = flight.copy()
        for event, kick in zip(truth, kicks):
            t = trace[:, 0] - event
            trace[:, 1:4] += np.maximum(t[:, None], 0) / 1000 * kick
            pulse = 2.6 * np.exp(-0.5 * (t / 3.5) ** 2)
            trace[:, 4:7] += pulse[:, None] * (kick / np.linalg.norm(kick))
        trace[:, 4:7] = np.clip(trace[:, 4:7], -2.0, 1.9921875)
        yield scenario, spacing, truth, trace


def match_events(truth, candidates):
    for size in range(min(len(truth), len(candidates)), 0, -1):
        feasible = []
        for expected in combinations(sorted(truth), size):
            for actual in combinations(sorted(candidates), size):
                errors = [abs(a - b) for a, b in zip(expected, actual)]
                if max(errors) <= MATCH_MS:
                    feasible.append(errors)
        if feasible:
            return min(feasible, key=sum)
    return []


def results_row(delivery, session, scenario, spacing, truth, method, candidates, penalty=""):
    errors = match_events(truth, candidates)
    return dict(delivery=delivery, session=session, scenario=scenario, spacing_ms=spacing, method=method,
                penalty_m2=penalty, true_times_ms=json.dumps(truth), candidate_times_ms=json.dumps(candidates),
                matched=len(errors), unmatched=len(candidates) - len(errors),
                exact=len(errors) == len(truth) == len(candidates), errors_ms=json.dumps(errors))


def tune_penalties(synthetic):
    sessions = sorted({r["session"] for r, _, _ in synthetic})
    choices = {}
    for session in sessions:
        score_by_penalty = {}
        for penalty in PENALTIES_M2:
            outcomes = {"control": [], "single": [], "pair": []}
            for meta, truth, pelt in synthetic:
                if meta["session"] == session:
                    continue
                candidates = pelt[penalty]
                group = meta["scenario"] if len(truth) < 2 else "pair"
                outcomes[group].append(len(match_events(truth, candidates)) == len(truth) == len(candidates))
            score_by_penalty[penalty] = float(np.mean([np.mean(values) for values in outcomes.values()]))
        choices[session] = dict(penalty_m2=max(PENALTIES_M2, key=lambda p: (score_by_penalty[p], p)),
                                training_balanced_exact=score_by_penalty)
    return choices


def pelt_sensitivity(synthetic):
    """Describe the trade-off over fixed penalties on all evaluation windows."""
    results = {}
    for penalty in PENALTIES_M2:
        controls = sum(bool(pelt[penalty]) for _, truth, pelt in synthetic if not truth)
        pairs = {spacing: {"both": 0, "exact": 0} for spacing in SPACINGS_MS}
        for meta, truth, pelt in synthetic:
            if len(truth) == 2 and len(match_events(truth, pelt[penalty])) == 2:
                pairs[meta["spacing"]]["both"] += 1
                pairs[meta["spacing"]]["exact"] += len(pelt[penalty]) == 2
        results[penalty] = dict(false_positive_controls=controls, pairs_by_spacing=pairs)
    return results


def summarise_seeded(rows):
    summary = {}
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        controls = [r for r in selected if r["scenario"] == "control"]
        singles = [r for r in selected if r["scenario"] == "single"]
        spacing_summary = {}
        for spacing in SPACINGS_MS:
            pair = [r for r in selected if r["spacing_ms"] == spacing]
            successful = [r for r in pair if r["matched"] == 2]
            errors = [e for r in successful for e in json.loads(r["errors_ms"])]
            spacing_summary[spacing] = dict(cases=len(pair), both=len(successful),
                                            exact=sum(r["exact"] for r in pair),
                                            median_matched_error_ms=float(np.median(errors)) if errors else None,
                                            by_scenario={scenario: sum(r["scenario"] == scenario for r in successful)
                                                         for scenario in ("turn", "reversal")})
        summary[method] = dict(controls=len(controls), false_positive_controls=sum(not r["exact"] for r in controls),
                               single_matched=sum(r["matched"] == 1 for r in singles),
                               single_exact=sum(r["exact"] for r in singles), pairs_by_spacing=spacing_summary)
    return summary


def summarise_real(rows):
    result = {}
    for method in METHODS:
        chosen = [r for r in rows if r["method"] == method]
        stated_pairs = [r for r in chosen if r["reviewer_sequence"] == "BAT_THEN_PAD"]
        result[method] = dict(scored=len(chosen), candidate_counts=dict(Counter(r["count"] for r in chosen)),
                              with_close_pair=sum(r["pair_within_20ms"] for r in chosen),
                              reviewer_bat_then_pad=len(stated_pairs),
                              reviewer_bat_then_pad_with_two_candidates=sum(r["count"] >= 2 for r in stated_pairs))
    return result


def plot_pairs(summary, output):
    fig, axes = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for method, label, style, color in (
            ("pelt", "PELT", "-", "#bc531b"), ("acceleration", "Acceleration detector", "-", "#16697a"),
            ("dscm", "DSCM", "-", "#526175"), ("acceleration_10ms", "Acceleration (10 ms merge)", "--", "#16697a"),
            ("dscm_10ms", "DSCM (10 ms merge)", "--", "#526175")):
        by_spacing = summary[method]["pairs_by_spacing"]
        values = [100 * r["both"] / r["cases"] for r in by_spacing.values()]
        axes.plot(list(by_spacing), values, linestyle=style, marker="o", color=color, label=label)
    axes.set(xlabel="Time between injected impacts (ms)", ylabel="Both impacts matched within 6 ms (%)",
             xticks=SPACINGS_MS, ylim=(-3, 103))
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color="#e5e7eb")
    axes.legend(frameon=False, loc="upper left")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    with (ROOT / "outputs/tables/reviewer_contact_labels.csv").open(newline="", encoding="utf-8-sig") as file:
        review = {int(r["delivery"]): r["reviewer_sequence"] for r in csv.DictReader(file)
                  if r["reviewer_disagreement"] != "True"}
    deliveries = load_deliveries(config)
    synthetic, rows, original = [], [], []
    adequately_sampled = Counter()
    for delivery, (session, release, bounce, contact, samples) in deliveries.items():
        trace = np.array(samples, dtype=float)
        flight = clean_flight(trace, release, bounce, config["gap_ms"])
        if flight is not None:
            times = np.unique(flight[flight[:, 7] == 1, 0])
            for spacing in SPACINGS_MS:
                adequately_sampled[spacing] += int(np.sum(abs(times) < spacing / 2) >= MIN_SEGMENT)
            for scenario, spacing, truth, injected in seeded_flights(flight):
                meta = dict(delivery=delivery, session=session, scenario=scenario, spacing=spacing)
                synthetic.append((meta, truth, pelt_candidates(injected, config["gap_ms"], PENALTIES_M2)))
                for method, candidates in baseline_candidates(injected, config).items():
                    rows.append(results_row(**meta, truth=truth, method=method, candidates=candidates))
        if contact is not None:
            trace[:, 0] -= contact
            original.append((delivery, session, trace))
    choices = tune_penalties(synthetic)
    for meta, truth, pelt in synthetic:
        penalty = choices[meta["session"]]["penalty_m2"]
        rows.append(results_row(**meta, truth=truth, method="pelt", candidates=pelt[penalty], penalty=penalty))
    raw_rows = []
    for delivery, session, trace in original:
        penalty = choices[session]["penalty_m2"]
        methods = baseline_candidates(trace, config)
        methods["pelt"] = pelt_candidates(trace, config["gap_ms"], [penalty])[penalty]
        for method, events in methods.items():
            raw_rows.append(dict(delivery=delivery, session=session, method=method,
                                 reviewer_sequence=review.get(delivery, ""), count=len(events),
                                 pair_within_20ms=any(t <= 20 for t in np.diff(events)),
                                 candidate_times_ms=json.dumps(events)))
    summary = dict(snapshot_deliveries=len(deliveries), raw_marker_windows=len(original),
                   injection_deliveries=len({r["delivery"] for r in rows}), penalty_selection=choices,
                   injection_deliveries_with_three_positions_between_changes=dict(adequately_sampled),
                   synthetic=summarise_seeded(rows), raw=summarise_real(raw_rows),
                   pelt_fixed_penalty_sensitivity=pelt_sensitivity(synthetic))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir, "pelt_injection_results", rows)
    write_csv(args.output_dir, "pelt_raw_candidates", raw_rows)
    (args.output_dir / "pelt_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_pairs(summary["synthetic"], args.output_dir / "pelt_close_impacts.png")
    for method, stats in summary["synthetic"].items():
        print(method, [stats["pairs_by_spacing"][s]["both"] for s in SPACINGS_MS],
              "control false positives", stats["false_positive_controls"])


if __name__ == "__main__":
    main()
