"""Replay a clipping-aware acceleration baseline without changing the Arc detector."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit import ROOT, write_csv
from benchmark_arc_pelt import clean_flight, load_deliveries
from clipping_acceleration import MERGE_MS, detect as detect_acceleration
from prototype import plt


MIN_CLEAN_SAMPLES = 4
SUPPORT_SWEEP = (3, 4, 6, 8)
CONTACT_HALF_WIDTH_MS = 50
QUIET_GUARD_MS = 100


def detect(trace, config, minimum_support):
    return detect_acceleration(trace[:, 0], trace[:, 4:7], config, minimum_support)


def compare_groups(time, old, new, select):
    """Count new cores with no shared threshold-crossing sample in the old detector."""
    old = [(p, group) for p, group in old if select(time[p])]
    new = [(p, group) for p, group in new if select(time[p])]
    old_points = {sample for _, group in old for sample in group}
    new_points = {sample for _, group in new for sample in group}
    return dict(legacy_peaks_ms=[round(float(time[p]), 4) for p, _ in old],
                masked_peaks_ms=[round(float(time[p]), 4) for p, _ in new],
                new_cores=sum(old_points.isdisjoint(group) for _, group in new),
                lost_cores=sum(new_points.isdisjoint(group) for _, group in old))


def score_delivery(delivery, result, release, bounce, contact):
    time, origin, _, clipped, _, _, _, _, old, new = result
    scopes = [('whole_stream', time, lambda _: True)]
    if contact is not None:
        scopes.append(('contact_pm50ms', time - (contact - origin), lambda t: abs(t) <= CONTACT_HALF_WIDTH_MS))
    if release is not None and bounce is not None:
        lo, hi = release - origin + QUIET_GUARD_MS, bounce - origin - QUIET_GUARD_MS
        if np.any((time >= lo) & (time <= hi)):
            scopes.append(('guarded_prebounce_flight', time, lambda t: lo <= t <= hi))
    for scope, clock, select in scopes:
        for merge in MERGE_MS:
            metrics = compare_groups(clock, old[merge], new[merge], select)
            rail_samples = int(sum(select(clock[i]) for i in np.flatnonzero(clipped)))
            yield dict(delivery=delivery, scope=scope, merge_ms=merge, rail_samples=rail_samples, **metrics)


def summarize(rows):
    output = {}
    for scope in sorted({r['scope'] for r in rows}):
        output[scope] = {}
        for merge in MERGE_MS:
            chosen = [r for r in rows if r['scope'] == scope and r['merge_ms'] == merge]
            output[scope][merge] = dict(
                deliveries=len(chosen), windows_with_rail_samples=sum(r['rail_samples'] > 0 for r in chosen),
                legacy_candidates=sum(len(r['legacy_peaks_ms']) for r in chosen),
                masked_candidates=sum(len(r['masked_peaks_ms']) for r in chosen),
                legacy_windows_with_candidate=sum(bool(r['legacy_peaks_ms']) for r in chosen),
                masked_windows_with_candidate=sum(bool(r['masked_peaks_ms']) for r in chosen),
                new_cores=sum(r['new_cores'] for r in chosen),
                windows_with_new_cores=sum(r['new_cores'] > 0 for r in chosen),
                lost_cores=sum(r['lost_cores'] for r in chosen),
                windows_with_changed_peaks=sum(r['legacy_peaks_ms'] != r['masked_peaks_ms'] for r in chosen))
    return output


def detail_46(result, bounce, contact, output):
    time, origin, mag, clipped, before, after, support, threshold, old, new = result
    since_bounce = time - (bounce - origin)
    contact_offset = time - (contact - origin)
    around = abs(contact_offset) <= CONTACT_HALF_WIDTH_MS
    rows = []
    for i in np.flatnonzero(around):
        rows.append(dict(ms_after_arc_bounce=since_bounce[i], ms_from_arc_contact=contact_offset[i],
                         near_rail=bool(clipped[i]), clean_samples_in_baseline=int(support[i]),
                         magnitude=mag[i], legacy_baseline=mag[i]-before[i], masked_baseline=mag[i]-after[i],
                         legacy_excess=before[i], masked_excess=after[i], threshold=threshold[i]))
    write_csv(output, 'delivery46_baseline_samples', rows)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.3), sharex=True, sharey=True, layout='constrained')
    for panel, excess, events, title in zip(axes, (before, after), (old, new),
                                            ('Current rolling median', 'Rolling median excluding clipped readings')):
        panel.plot(since_bounce[around], excess[around], 'o-', color='#1b687a', label='Excess acceleration')
        panel.plot(since_bounce[around], threshold[around], '--', color='#576675', label='Detector threshold')
        hits = [p for p, _ in events[10] if around[p]]
        panel.scatter(since_bounce[hits], excess[hits], marker='x', s=105, color='#ba4e22',
                      label='Candidate with 10 ms merge', zorder=5)
        panel.set(title=title, ylabel='Acceleration units')
        if panel is axes[0]:
            panel.legend(loc='upper right', frameon=False, fontsize=8)
        panel.spines[['top', 'right']].set_visible(False)
    axes[-1].set_xlabel('Milliseconds after the Arc bounce marker')
    fig.savefig(output / 'delivery46_clipping_baseline.png', dpi=155)
    plt.close(fig)
    return {name: {merge: [dict(peak_ms=float(since_bounce[p]), start_ms=float(since_bounce[core[0]]),
                               end_ms=float(since_bounce[core[-1]]), peak_clipped=bool(clipped[p]))
                           for p, core in events[merge] if around[p]] for merge in MERGE_MS}
            for name, events in (('legacy', old), ('masked', new))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    deliveries = load_deliveries(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_support = {minimum: [] for minimum in SUPPORT_SWEEP}
    sweep = {}
    for delivery, (_, release, bounce, contact, samples) in deliveries.items():
        trace = np.array(samples, dtype=float)
        quiet = clean_flight(trace, release, bounce, config['gap_ms'])
        for minimum, rows in rows_by_support.items():
            full = detect(trace, config, minimum)
            rows.extend(score_delivery(delivery, full, release, bounce, contact))
            if quiet is not None:
                time, origin, _, clipped, _, _, _, _, old, new = detect(quiet, config, minimum)
                clock = time + origin
                for merge in MERGE_MS:
                    metrics = compare_groups(clock, old[merge], new[merge], lambda t: abs(t) <= CONTACT_HALF_WIDTH_MS)
                    rows.append(dict(delivery=delivery, scope='pelt_quiet_controls', merge_ms=merge,
                                     rail_samples=int(sum(clipped & (abs(clock) <= CONTACT_HALF_WIDTH_MS))), **metrics))
            if delivery != 46:
                continue
            if minimum == MIN_CLEAN_SAMPLES:
                target = detail_46(full, bounce, contact, args.output_dir)
            t, origin, _, _, _, new_excess, clean_count, threshold, _, new = full
            since_bounce = t - (bounce - origin)
            near = abs(t - (contact - origin)) <= CONTACT_HALF_WIDTH_MS
            second = np.flatnonzero((since_bounce > 125) & (since_bounce < 127))[0]
            sweep[minimum] = dict(peaks_after_bounce_ms={merge: [float(since_bounce[p])
                    for p, _ in new[merge] if near[p]] for merge in MERGE_MS},
                    second_rise_excess=float(new_excess[second]), second_rise_clean_samples=int(clean_count[second]),
                    threshold=float(threshold[second]))
    rows = rows_by_support[MIN_CLEAN_SAMPLES]
    summary = dict(minimum_clean_samples=MIN_CLEAN_SAMPLES, deliveries=len(deliveries),
                   delivery46=target, delivery46_support_sensitivity=sweep,
                   all_deliveries=summarize(rows), other_deliveries=summarize([r for r in rows if r['delivery'] != 46]),
                   other_deliveries_by_support={n: summarize([r for r in values if r['delivery'] != 46])
                                                for n, values in rows_by_support.items()})
    write_csv(args.output_dir, 'clipping_comparison', [
        dict(minimum_clean_samples=n, **{k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
        for n, values in rows_by_support.items() for row in values])
    (args.output_dir / 'clipping_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
