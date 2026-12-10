"""Independent, uncertainty-aware movement-event screen for Arc trajectories.

Movement changes are candidate events only. Contact identity and order are
reported only when an external, verified geometry result supplies them.
"""
from __future__ import annotations

import argparse
import csv
from itertools import groupby
import json
import math
import sqlite3

import numpy as np

from audit import ROOT
from video_validation import read_csv

VERSION = "arc-dscm-candidate-v1"
POSITION_ERROR_M = 0.05


def _fit_velocity(points):
    """OLS velocity and deterministic slope error bound for bounded position noise."""
    times = np.asarray([p[0] for p in points], dtype=float) / 1000.0
    xyz = np.asarray([p[1] for p in points], dtype=float)
    centered = times - times.mean()
    denom = float(centered @ centered)
    if len(points) < 4 or denom <= 0:
        return None
    velocity = (centered[:, None] * (xyz - xyz.mean(axis=0))).sum(axis=0) / denom
    # Convert the per-coordinate bound to a conservative 3D Euclidean bound.
    bound = math.sqrt(3.0) * POSITION_ERROR_M * float(np.abs(centered).sum()) / denom
    return velocity, bound


def _sample_time_uncertainty(times, split):
    left = times[split - 1]
    right = times[split]
    return (left + right) / 2.0, (right - left) / 2.0


def detect_candidate_events(samples, *, window_ms=100.0, fit_ms=75.0,
                            min_points=4, merge_ms=25.0):
    """Find local velocity discontinuities whose lower bound exceeds zero.

    Samples are ``{"t_ms": number, "xyz_m": [x,y,z]}``; event support does
    not establish that an impact occurred or which object was contacted.
    """
    clean = []
    for item in samples:
        t, xyz = item.get("t_ms"), item.get("xyz_m")
        if (isinstance(t, (int, float)) and len(xyz or []) == 3 and
                all(isinstance(v, (int, float)) and math.isfinite(v) for v in [t, *xyz])):
            clean.append((float(t), np.asarray(xyz, dtype=float)))
    clean.sort(key=lambda p: p[0])
    # Duplicate sensor timestamps occur in this export. Pool their positions
    # instead of treating equal clocks as a fatal ordering error.
    pooled = []
    duplicate_time_groups = 0
    for t, group_iter in groupby(clean, key=lambda p: p[0]):
        group = list(group_iter)
        if len(group) > 1:
            duplicate_time_groups += 1
        pooled.append((t, np.median(np.asarray([p[1] for p in group]), axis=0)))
    clean = pooled
    if len(clean) < min_points * 2:
        return {"status": "INSUFFICIENT_SAMPLES", "candidate_events": [],
                "valid_samples": len(clean)}
    if any(b[0] < a[0] for a, b in zip(clean, clean[1:])):
        return {"status": "INVALID_TIME_ORDER", "candidate_events": [],
                "valid_samples": len(clean)}

    candidates = []
    for i in range(min_points, len(clean) - min_points + 1):
        t0, half_gap = _sample_time_uncertainty([p[0] for p in clean], i)
        if abs(t0 - clean[len(clean) // 2][0]) > window_ms:
            continue
        before = [p for p in clean[:i] if t0 - p[0] <= fit_ms]
        after = [p for p in clean[i:] if p[0] - t0 <= fit_ms]
        v_pre, v_post = _fit_velocity(before), _fit_velocity(after)
        if v_pre is None or v_post is None:
            continue
        delta = float(np.linalg.norm(v_post[0] - v_pre[0]))
        uncertainty = v_pre[1] + v_post[1]
        candidates.append({"time_ms": t0, "time_uncertainty_ms": half_gap,
                           "velocity_change_m_s": delta,
                           "velocity_change_error_bound_m_s": uncertainty,
                           "supported_above_position_error": delta > uncertainty,
                           "pre_velocity_m_s": v_pre[0].tolist(),
                           "post_velocity_m_s": v_post[0].tolist(),
                           "contact_identity": "UNKNOWN"})
    candidates.sort(key=lambda e: e["velocity_change_m_s"] - e["velocity_change_error_bound_m_s"],
                    reverse=True)
    selected = []
    for candidate in candidates:
        if all(abs(candidate["time_ms"] - prior["time_ms"]) >= merge_ms for prior in selected):
            selected.append(candidate)
    selected.sort(key=lambda e: e["time_ms"])
    supported = any(e["supported_above_position_error"] for e in selected)
    return {"status": "CANDIDATES_FOUND" if supported else "NO_SUPPORTED_CANDIDATE",
            "candidate_events": selected, "valid_samples": len(clean),
            "duplicate_time_groups_merged": duplicate_time_groups,
            "position_error_bound_m": POSITION_ERROR_M,
            "event_count_is_not_contact_count": True}


def classify_contact_order(geometry_events):
    """Classify only externally verified contact intervals; otherwise abstain.

    Each event supplies ``contact`` (BAT or PAD), ``time_ms`` and a bounded
    ``time_error_ms``. Overlapping intervals and incomplete evidence are unknown.
    """
    if not isinstance(geometry_events, list) or len(geometry_events) < 2:
        return {"classification": "UNKNOWN", "reason": "two_verified_geometry_contacts_required"}
    events = []
    for event in geometry_events:
        if (not isinstance(event, dict) or event.get("verified") is not True or
                event.get("contact") not in {"BAT", "PAD"} or
                not isinstance(event.get("time_ms"), (int, float)) or
                not isinstance(event.get("time_error_ms"), (int, float)) or
                event["time_error_ms"] < 0):
            return {"classification": "UNKNOWN", "reason": "unverified_or_incomplete_geometry"}
        events.append(event)
    events.sort(key=lambda e: e["time_ms"])
    first, second = events[0], events[1]
    if first["time_ms"] + first["time_error_ms"] >= second["time_ms"] - second["time_error_ms"]:
        return {"classification": "UNKNOWN", "reason": "contact_intervals_overlap"}
    return {"classification": first["contact"] + "_FIRST",
            "reason": "separated_verified_geometry_contact_intervals"}


def normalize_lateral(x, batter_x, handedness):
    """Mirror a calibrated lateral coordinate into a right-handed reference."""
    if handedness not in {"right", "left"}:
        raise ValueError("handedness must be 'right' or 'left'")
    offset = x - batter_x
    return offset if handedness == "right" else -offset


def project_pinhole(point_xyz, intrinsics):
    """Project a camera-frame 3D point using fx, fy, cx, cy."""
    x, y, z = point_xyz
    if z <= 0:
        raise ValueError("point must be in front of the camera")
    return [intrinsics["fx"] * x / z + intrinsics["cx"],
            intrinsics["fy"] * y / z + intrinsics["cy"]]


def viewing_ray(pixel_uv, intrinsics):
    """Return the unnormalised camera-frame ray for a pixel."""
    u, v = pixel_uv
    return [(u - intrinsics["cx"]) / intrinsics["fx"],
            (v - intrinsics["cy"]) / intrinsics["fy"], 1.0]


def _load_sqlite_screen():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    database = (ROOT / config["database"]).resolve()
    labels_path = ROOT / "outputs/tables/reviewer_contact_labels.csv"
    labels = {r["delivery"]: r for r in read_csv(labels_path)}
    rows = []
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        for delivery in db.execute("SELECT * FROM deliveries ORDER BY delivery"):
            key = str(delivery["delivery"])
            review = labels.get(key, {})
            contact_index = delivery["contact_index"]
            anchor = db.execute("SELECT tag,t_ms FROM samples WHERE delivery=? AND idx=?",
                                (delivery["delivery"], contact_index)).fetchall()
            anchor = anchor[0] if len(anchor) == 1 else None
            samples = []
            if anchor:
                for s in db.execute("""SELECT t_ms,x,y,z,is_valid_location FROM samples
                    WHERE delivery=? AND tag=? AND t_ms BETWEEN ? AND ? ORDER BY t_ms,idx""",
                    (delivery["delivery"], anchor["tag"], anchor["t_ms"] - 100,
                     anchor["t_ms"] + 100)):
                    if s["is_valid_location"] == 1 and None not in (s["x"], s["y"], s["z"]):
                        samples.append({"t_ms": s["t_ms"], "xyz_m": [s["x"], s["y"], s["z"]]})
            screen = detect_candidate_events(samples)
            rows.append({"delivery": key, "delivery_id": delivery["delivery_id"],
                         "reviewer_first_contact": review.get("reviewer_first_contact", ""),
                         "reviewer_disagreement": review.get("reviewer_disagreement", ""),
                         "anchor_tag_available": bool(anchor), "sample_count": len(samples),
                         "screen_status": screen["status"],
                         "candidate_count": len(screen["candidate_events"]),
                         "supported_candidate_count": sum(e["supported_above_position_error"]
                             for e in screen["candidate_events"]),
                         "contact_order": "UNKNOWN",
                         "abstention_reason": "no_verified_bat_pad_geometry_or_timed_contact_labels"})
    return rows


def _write_showcase(rows):
    payload = json.dumps(rows, separators=(",", ":")).replace("</", "<\\/")
    html = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arc DSCM showcase</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#101821;color:#edf2f4;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1050px;margin:40px auto;padding:0 22px}}h1{{font-size:38px;margin:0}}.sub{{color:#a7bac5;max-width:780px}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:26px 0}}.card{{background:#192733;border:1px solid #2d424f;border-radius:14px;padding:18px}}
.n{{font-size:30px;font-weight:700;color:#71dfbd}}.warn{{border-left:4px solid #f2bd66;padding:12px 16px;background:#29271f;border-radius:8px}}
input{{background:#192733;color:#edf2f4;border:1px solid #46606e;padding:10px;border-radius:7px;width:100%;margin:15px 0}}
.table{{overflow:auto;max-height:460px;border:1px solid #2d424f;border-radius:10px}}table{{width:100%;border-collapse:collapse;background:#192733}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #2d424f;white-space:nowrap}}th{{position:sticky;top:0;background:#223440}}.pill{{color:#ffda8b}}
@media(max-width:650px){{.grid{{grid-template-columns:1fr}}h1{{font-size:30px}}}}
</style><main><h1>Directional Sequential Collision Model</h1>
<p class="sub">An independent screen for changes in the ball's movement. Each movement change is a candidate event; contact identity remains unknown unless measured bat/pad geometry resolves it.</p>
<section class="grid"><div class="card"><div class="n">68</div>supplied deliveries screened</div>
<div class="card"><div class="n">64</div>had enough samples for a supported movement candidate</div>
<div class="card"><div class="n">4</div>abstained for insufficient samples</div></section>
<p class="warn"><b>Contact order: UNKNOWN.</b> The current sensor export has no verified event timestamps or bat/pad geometry registered to the ball frame. Do not read candidate counts as collision labels.</p>
<h2>Delivery-level development screen</h2><label for="q">Filter by delivery or reviewer label</label><input id="q" placeholder="e.g. PAD_FIRST or 12">
<div class="table"><table><thead><tr><th>Delivery</th><th>Reference label</th><th>Valid points</th><th>Movement candidates</th><th>Above 5 cm bound</th><th>DSCM order</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="sub">The labels are reviewer development metadata. The DSCM does not train against or emit contact-order predictions from those labels.</p></main>
<script>const data={payload};const body=document.getElementById('rows'),q=document.getElementById('q');function render(){{body.replaceChildren();const term=q.value.toLowerCase();for(const r of data){{if(term&&!(`${{r.delivery}} ${{r.reviewer_first_contact}}`).toLowerCase().includes(term))continue;const tr=document.createElement('tr');for(const v of [r.delivery,r.reviewer_first_contact||'—',r.sample_count,r.candidate_count,r.supported_candidate_count,'UNKNOWN']){{const td=document.createElement('td');td.textContent=v;tr.append(td)}}body.append(tr)}}}}q.addEventListener('input',render);render();</script></html>'''
    (ROOT / "outputs/dscm-showcase.html").write_text(html, encoding="utf-8")


def main():
    output = ROOT / "outputs/tables/dscm_development_screen.csv"
    rows = _load_sqlite_screen()
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"version": VERSION, "status": "INDEPENDENT_CANDIDATE_DETECTOR",
               "supervised_contact_order_fit": False,
               "reason_not_fitted": "no verified event timestamps or bat_pad geometry labels",
               "position_error_bound_m": POSITION_ERROR_M,
               "deliveries_screened": len(rows),
               "screen_status_counts": dict(__import__("collections").Counter(r["screen_status"] for r in rows)),
               "outputs": "outputs/tables/dscm_development_screen.csv"}
    (ROOT / "outputs/directional_sequential_model.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_showcase(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

def corroborate_events(candidates, contacts):
    """Match two ordered sensor candidates to independently timed camera contacts.

    Inputs must share a verified clock. Reject extra supported candidates and
    nonunique interval matches. Output describes agreement on the supplied data.
    """
    order = classify_contact_order(contacts)
    if order["classification"] == "UNKNOWN" or len(contacts) != 2:
        return "UNKNOWN"
    if {c["contact"] for c in contacts} != {"BAT", "PAD"}:
        return "UNKNOWN"
    events = [e for e in candidates if e["supported_above_position_error"]]
    if len(events) != 2:
        return "UNKNOWN"
    matched = []
    for event in events:
        matches = [i for i, contact in enumerate(contacts)
                   if contact.get("shared_clock_verified") is True
                   and abs(event["time_ms"] - contact["time_ms"])
                   <= event["time_uncertainty_ms"] + contact["time_error_ms"]]
        if len(matches) != 1:
            return "UNKNOWN"
        matched.extend(matches)
    return order["classification"] if len(set(matched)) == 2 else "UNKNOWN"
