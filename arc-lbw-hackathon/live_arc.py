"""Build the live Arc-only evidence record and replay the verified development cases."""
import argparse
from functools import lru_cache
import json
import math
from contextlib import closing
import sqlite3
from pathlib import Path

from audit import ROOT, write_csv
from video_validation import read_csv


@lru_cache(maxsize=1)
def acceleration_config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def number(record, field):
    value = record.get(field)
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number or null")
    return value


def coordinates(delivery, field, dimensions):
    values = delivery.get(field)
    if values is None:
        return None
    if (not isinstance(values, list) or len(values) != dimensions or
            any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
        raise ValueError(f"{field} must contain {dimensions} finite numbers")
    return values


def contact_features(record):
    speed = number(record, "speed_mph")
    bounce = number(record, "bounce_t_ms")
    contact = number(record, "contact_t_ms")
    point = coordinates(record, "contact_xyz_m", 3)
    pitch = coordinates(record, "pitched_xz_m", 2)
    if (None in (speed, bounce, contact, point, pitch) or
            speed <= 0 or contact < bounce):
        return None
    return [speed, contact - bounce, *pitch, *point]


def logit_contributions(features, model):
    return [(value - mean) / scale * weight for value, mean, scale, weight in
            zip(features, model["mean"], model["scale"], model["weights"], strict=True)]


def lbw_outcome(contact_class, would_hit):
    if contact_class == "BAT_FIRST":
        return "NOT_LBW_ON_CONTACT_ORDER"
    if contact_class == "PAD_FIRST" and would_hit is not None:
        return "LBW_CANDIDATE" if would_hit else "NOT_LBW_ON_TRAJECTORY"
    return "INCONCLUSIVE"


def evaluate(delivery, model=None):
    """Accept one normalized Arc delivery, with optional tracked markers and projection."""
    identifier = delivery.get("delivery_id")
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("delivery_id must be a non-empty string")
    release = number(delivery, "release_t_ms")
    bounce = number(delivery, "bounce_t_ms")
    contact = number(delivery, "contact_t_ms")
    speed = number(delivery, "speed_mph")
    would_hit = delivery.get("would_hit_stumps")
    if would_hit is not None and type(would_hit) is not bool:
        raise ValueError("would_hit_stumps must be boolean or null")
    position = coordinates(delivery, "contact_xyz_m", 3)
    pitch = coordinates(delivery, "pitched_xz_m", 2)
    flags = []
    if contact is None:
        flags.append("tracked_contact_marker_missing")
    if bounce is not None and contact is not None and contact < bounce:
        flags.append("tracked_contact_precedes_bounce")
    if would_hit is None:
        flags.append("arc_stump_projection_unavailable")
    contact_class, score, source = "UNCERTAIN", None, "none"
    geometry = delivery.get("collision_geometry")
    if geometry is not None:
        valid_geometry = (isinstance(geometry, dict) and
                          geometry.get("model") == "moving_triangle_mesh_finite_ball_v1" and
                          geometry.get("schema_version") == 1 and
                          geometry.get("measured_video_evidence") is True and
                          geometry.get("abstention_reasons") == [])
        geometry_class = geometry.get("class") if isinstance(geometry, dict) else None
        if valid_geometry and geometry_class in {"PREDICTED_BAT_FIRST", "PREDICTED_PAD_FIRST"}:
            contact_class = "BAT_FIRST" if geometry_class == "PREDICTED_BAT_FIRST" else "PAD_FIRST"
            source = "registered_video_geometry"
        elif valid_geometry and geometry_class == "NO_COLLISION_IN_HORIZON":
            flags.append("no_collision_in_geometry_horizon")
            source = "registered_video_geometry"
        else:
            flags.append("collision_geometry_unverified_or_uncertain")
            if isinstance(geometry, dict) and isinstance(geometry.get("abstention_reasons"), list):
                flags.extend(f"collision_geometry:{reason}"
                             for reason in geometry["abstention_reasons"])
            source = "registered_video_geometry"
    elif model is None:
        flags.append("ball_only_contact_order_unvalidated")
    else:
        source = "ball_only_model"
        features = contact_features(delivery)
        if features is None:
            flags.append("required_model_features_missing_or_invalid")
        else:
            logit = model["intercept"] + sum(logit_contributions(features, model))
            score = 1 / (1 + math.exp(-max(-700, min(700, logit))))
            threshold = model["score_threshold"]
            if score >= threshold:
                contact_class = "BAT_FIRST"
                source = "ball_only_model"
            elif score <= 1 - threshold:
                contact_class = "PAD_FIRST"
                source = "ball_only_model"
            else:
                flags.append("contact_score_in_abstention_band")
    decision = lbw_outcome(contact_class, would_hit)
    model_score_calibrated = (model.get("score_calibrated") is True
                              if source == "ball_only_model" else None)
    model_calibration_status = None
    if source == "ball_only_model":
        model_calibration_status = (model.get("calibration_status") or
                                    "uncalibrated_no_session_level_calibration")
    result = {"delivery_id": identifier, "speed_mph": speed, "release_t_ms": release,
            "bounce_t_ms": bounce, "pitched_xz_m": pitch,
            "tracked_contact_t_ms": contact, "tracked_contact_xyz_m": position,
            "bounce_to_tracked_contact_ms": contact - bounce if None not in (bounce, contact) else None,
            "arc_would_hit_stumps": would_hit, "contact_class": contact_class,
            "contact_class_source": source,
            "contact_model_score_calibrated": model_score_calibrated,
            "contact_model_calibration_status": model_calibration_status,
            "contact_model_version": (geometry.get("model") if source == "registered_video_geometry"
                                       else model["version"] if model else None),
            "bat_first_model_score": score, "prototype_result": decision, "quality_flags": flags}
    if "acceleration_samples" in delivery:
        from clipping_acceleration import review_acceleration

        result["acceleration_review"] = review_acceleration(delivery, acceleration_config())
    return result


def optional(row, field):
    return float(row[field]) if row.get(field) else None


def replay():
    tables = ROOT / "outputs/tables"
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    database = (ROOT / config["database"]).resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        ball_fields = {str(delivery): (speed, [x, y, z])
                       for delivery, speed, x, y, z in db.execute(
                           "SELECT delivery, speed_mph, contact_x, contact_y, contact_z FROM deliveries")}
    verified = {row["delivery"]: row for row in read_csv(tables / "video_annotations.csv")
                if row["visual_verified"] == "true"}
    quality = {row["delivery"]: row for row in read_csv(tables / "delivery_quality.csv")}
    events = read_csv(tables / "event_features.csv")
    overlaps = {(row["delivery"], row["event_id"]) for row in
                read_csv(tables / "delivery_12_interval_comparison.csv")
                if row["camera_constraint"] == "shared" and row["core_overlap"] == "True"}
    rows = []
    for key, reference in verified.items():
        metadata = quality[key]
        speed, position = ball_fields[key]
        nearby = [row for row in events if row["delivery"] == key and row["contact_offset_ms"]
                  and abs(float(row["contact_offset_ms"])) <= 50]
        # This tolerance is for development triage around the Arc marker only.
        event = min(nearby, key=lambda row: abs(float(row["contact_offset_ms"])), default={})
        live = evaluate({"delivery_id": metadata["delivery_id"],
                         "bounce_t_ms": optional(metadata, "bounce_t_ms"),
                         "contact_t_ms": optional(metadata, "contact_t_ms"),
                         "speed_mph": speed,
                         "contact_xyz_m": position if None not in position else None})
        rows.append({"delivery": key, "verified_video_label": reference["label"],
                     "video_label_source": reference["label_source"],
                     "timing_status": ("local_video_interval_overlap" if (key, event.get("event_id")) in overlaps
                                       else "tracker_marker_only" if event else "no_candidate_within_50ms_of_marker"),
                     "nearest_candidate_id": event.get("event_id"), "candidate_minus_arc_marker_ms":
                     event.get("contact_offset_ms"), "clipping_flag": event.get("clipping_flag"),
                     "accel_peak": event.get("accel_peak"), "trajectory_status": event.get("trajectory_status"),
                     "pre_speed_m_s": event.get("pre_speed_m_s"), "post_speed_m_s": event.get("post_speed_m_s"),
                     "direction_change_deg": event.get("direction_change_deg"), **live})
    write_csv(tables, "ball_only_development_cases", rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", help="One JSON object per line on stdin, or a JSONL file")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.replay:
        print(f"Replayed {replay()} visually verified development deliveries")
    else:
        import sys

        model = json.loads(args.model.read_text(encoding="utf-8")) if args.model else None
        stream = sys.stdin if args.input is None else open(args.input, encoding="utf-8-sig")
        try:
            for line in stream:
                if line.strip():
                    print(json.dumps(evaluate(json.loads(line), model)), flush=True)
        finally:
            if stream is not sys.stdin:
                stream.close()
