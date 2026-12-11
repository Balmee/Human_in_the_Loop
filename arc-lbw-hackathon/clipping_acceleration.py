"""Parallel clipping-aware acceleration detector shared by replay and live evidence."""

import math

import numpy as np

from prototype import contiguous, impacts


MERGE_MS = (10, 25)
REVIEW_RADIUS_MS = 50
MIN_UNCLIPPED_SAMPLES = 6


def acceleration_trace(time, axes):
    """Use the prototype's highest-magnitude sample at repeated timestamps."""
    order = np.lexsort((-np.linalg.norm(axes, axis=1), time))
    unique, first = np.unique(time[order], return_index=True)
    return unique - unique[0], axes[order[first]], unique[0]


def detect(time, axes, config, minimum_support):
    time, axes, origin = acceleration_trace(time, axes)
    mag, old_excess, old_events = impacts(time, axes, config)
    clipped = (abs(axes) >= config['clip_level']).any(axis=1)
    new_excess = old_excess.copy()
    clean_count = np.zeros(time.size, dtype=int)
    thresholds = np.full(time.size, np.nan)
    sections = [s for s in contiguous(time, config['gap_ms']) if s.size >= 7]
    for section in sections:
        clock = time[section]
        clean = section[~clipped[section]]
        clean_clock = time[clean]
        half = config['baseline_ms'] / 2
        left = np.searchsorted(clean_clock, clock - half)
        right = np.searchsorted(clean_clock, clock + half, side='right')
        clean_count[section] = right - left
        for sample, a, b in zip(section, left, right):
            if b - a >= minimum_support:
                new_excess[sample] = mag[sample] - np.median(mag[clean[a:b]])
        # Keep the legacy section threshold to isolate the baseline change.
        excess = old_excess[section]
        mad = np.median(abs(excess - np.median(excess)))
        thresholds[section] = max(config['min_excess'], config['mad_multiplier'] * 1.4826 * mad)

    def groups(excess, merge):
        result = []
        for section in sections:
            eligible = section[excess[section] >= thresholds[section]]
            if eligible.size:
                for core in np.split(eligible, np.flatnonzero(np.diff(time[eligible]) > merge) + 1):
                    result.append((core[np.argmax(excess[core])], core))
        return result

    old = {merge: groups(old_excess, merge) for merge in MERGE_MS}
    for (_, original, *_), (_, replayed) in zip(old_events, old[config['merge_ms']], strict=True):
        if not np.array_equal(original, replayed):
            raise RuntimeError('Legacy detector replay differs from the prototype.')
    new = {merge: groups(new_excess, merge) for merge in MERGE_MS}
    return (time, origin, mag, clipped, old_excess, new_excess, clean_count, thresholds, old, new)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def review_groups(groups, times, clipped, excess, support, marker, bounce, turf, gap):
    candidates = []
    for peak, core in groups:
        if abs(times[peak] - marker) > REVIEW_RADIUS_MS:
            continue
        start, end = int(core[0]), int(core[-1])
        previous = float(times[start - 1]) if start and times[start] - times[start - 1] <= gap else None
        first = float(times[start])
        earliest = first if previous is None else previous
        reasons = []
        if bounce is not None and earliest - gap <= bounce <= first + gap:
            reasons.append("consistent_with_pitch_bounce")
        if any(earliest - gap <= event <= first + gap for event in turf):
            reasons.append("consistent_with_later_turf_bounce")
        candidates.append(dict(peak_t_ms=float(times[peak]), rise_interval_ms=[previous, first],
                               core_end_t_ms=float(times[end]), clipped=bool(clipped[core].any()),
                               unclipped_samples_at_rise=int(support[start]),
                               peak_excess=float(excess[peak]), review_flags=reasons,
                               surface="UNRESOLVED"))
    return candidates


def match_verified_contacts(candidates, contacts):
    """Associate independently verified contacts with unique, separated rises."""
    verified = []
    for row in contacts:
        if not isinstance(row, dict) or row.get("contact") not in {"BAT", "PAD"}:
            continue
        t, error = row.get("time_ms"), row.get("time_error_ms")
        if (row.get("verified") is True and row.get("shared_clock_verified") is True and
                finite(t) and finite(error) and error >= 0):
            verified.append((t - error, t + error, row["contact"]))
    verified.sort()
    if any(left[1] >= right[0] for left, right in zip(verified, verified[1:])):
        return []
    matches = []
    for lo, hi, surface in verified:
        indices = [i for i, e in enumerate(candidates) if e["rise_interval_ms"][0] is not None
                   and e["rise_interval_ms"][0] <= hi and lo <= e["rise_interval_ms"][1]]
        if len(indices) == 1:
            matches.append((indices[0], lo, hi, surface))
    if len({m[0] for m in matches}) != len(matches):
        return []
    if any(candidates[left[0]]["rise_interval_ms"][1] >= candidates[right[0]]["rise_interval_ms"][0]
           for left, right in zip(matches, matches[1:])):
        return []
    return matches


def review_acceleration(record, config):
    """Return candidate evidence. A sensor rise by itself has an unresolved surface."""
    samples = record.get("acceleration_samples")
    marker = record.get("contact_t_ms")
    if not isinstance(samples, list) or not samples or not finite(marker):
        return {"status": "acceleration_or_contact_marker_unavailable"}
    for sample in samples:
        if (not isinstance(sample, dict) or not finite(sample.get("t_ms")) or
                not isinstance(sample.get("axes"), list) or len(sample["axes"]) != 3 or
                not all(finite(a) for a in sample["axes"])):
            raise ValueError("acceleration_samples requires finite t_ms and three finite axes")
    time = np.array([s["t_ms"] for s in samples], dtype=float)
    axes = np.array([s["axes"] for s in samples], dtype=float)
    if time.min() > marker - REVIEW_RADIUS_MS or time.max() < marker + REVIEW_RADIUS_MS:
        return {"status": "contact_window_incomplete"}
    clock, origin, _, clipped, old_excess, new_excess, support, _, old, new = detect(
        time, axes, config, MIN_UNCLIPPED_SAMPLES)
    times = clock + origin
    bounce = record.get("bounce_t_ms")
    turf = record.get("turf_bounce_t_ms", [])
    geometry = record.get("dscm_geometry_events", [])
    if (bounce is not None and not finite(bounce) or not isinstance(turf, list) or
            not all(finite(t) for t in turf) or not isinstance(geometry, list)):
        raise ValueError("Invalid bounce timestamps or geometry-event list")
    legacy = review_groups(old[25], times, clipped, old_excess, support, marker, bounce, turf, config["gap_ms"])
    masked = review_groups(new[10], times, clipped, new_excess, support, marker, bounce, turf, config["gap_ms"])
    for _, core in new[25]:
        linked = [c for c in masked if times[core[0]] <= c["rise_interval_ms"][1]
                  <= times[core[-1]] and not c["review_flags"]]
        for candidate in linked[1:]:
            candidate["review_flags"].append("possible_continuation_of_earlier_rise")
    matches = match_verified_contacts(masked, geometry)
    for index, lo, hi, surface in matches:
        masked[index].update(surface=surface, verified_contact_interval_ms=[lo, hi])
    plausible = [c for c in masked if not c["review_flags"]]
    status = ("verified_contact_evidence" if matches else "contact_candidate_surface_unresolved" if plausible
              else "no_batter_contact_candidate")
    return dict(status=status, legacy_candidates=legacy, clipping_aware_candidates=masked,
                verified_contact_count=len(matches), unflagged_candidate_count=len(plausible))
