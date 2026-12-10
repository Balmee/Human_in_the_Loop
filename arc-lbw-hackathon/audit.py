import csv
import hashlib
import json
import math
import platform
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AXES = ("ax", "ay", "az")
POSITION = ("x", "y", "z")
MARKERS = ("release", "bounce", "contact")


def quantiles(values, name):
    values = sorted(values)
    result = {}
    for percent in (0, 10, 50, 90, 100):
        value = None
        if values:
            index = (len(values) - 1) * percent / 100
            base = int(index)
            value = values[base] + (index - base) * (values[math.ceil(index)] - values[base])
        result[f"{name}_p{percent}"] = value
    return result


def summarize(rows, config, deltas=None):
    if deltas is None:
        deltas = [b["t_ms"] - a["t_ms"] for a, b in zip(rows, rows[1:])]
    counts = Counter((row["delivery"], row["tag"], row["idx"]) for row in rows)
    return {
        "samples": len(rows),
        "deliveries": len({row["delivery"] for row in rows}),
        "duplicate_key_excess": sum(n - 1 for n in counts.values()),
        "zero_dt": sum(dt == 0 for dt in deltas),
        "negative_dt": sum(dt < 0 for dt in deltas),
        "large_dt": sum(dt > config["gap_ms"] for dt in deltas),
        **quantiles(deltas, "dt_ms"),
        **quantiles((dt for dt in deltas if dt > 0), "positive_dt_ms"),
        **{f"missing_{field}": sum(row[field] is None for row in rows)
           for field in (*AXES, *POSITION, "mag", "variance", "t_nano", "seq")},
        "valid_location": sum(row["is_valid_location"] == 1 for row in rows),
        "invalid_location": sum(row["is_valid_location"] == 0 for row in rows),
        "other_location_flag": sum(row["is_valid_location"] not in (0, 1) for row in rows),
        **quantiles((row["variance"] for row in rows if row["variance"] is not None), "variance"),
        **{f"{axis}_{stat}": func((row[axis] for row in rows if row[axis] is not None), default=None)
           for axis in (*AXES, "mag") for stat, func in (("min", min), ("max", max))},
        "rail_rows": sum(any(abs(row[axis]) >= config["clip_level"]
                             for axis in AXES if row[axis] is not None) for row in rows),
        "max_mag_norm_disagreement": max(
            (abs(row["mag"] - math.hypot(*(row[axis] for axis in AXES)))
             for row in rows if all(row[key] is not None for key in (*AXES, "mag"))),
            default=None),
    }


def write_csv(directory, name, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    database = (ROOT / config["database"]).resolve(strict=True)
    out = ROOT / config["output"]
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        deliveries = list(conn.execute("SELECT * FROM deliveries ORDER BY delivery"))
        samples = list(conn.execute("SELECT * FROM samples ORDER BY delivery, tag, idx, rowid"))
        videos = list(conn.execute("SELECT * FROM videos ORDER BY delivery, camera"))
    assert before == hashlib.sha256(database.read_bytes()).hexdigest(), "Database hash changed"

    streams = defaultdict(list)
    index = defaultdict(list)
    by_tag = defaultdict(list)
    deltas = defaultdict(list)
    delivery_tags = defaultdict(Counter)
    for row in samples:
        streams[row["delivery"], row["tag"]].append(row)
        index[row["delivery"], row["idx"]].append(row)
        by_tag[row["tag"]].append(row)
        delivery_tags[row["delivery"]][row["tag"]] += 1
    for (_, tag), rows in streams.items():
        deltas[tag].extend(b["t_ms"] - a["t_ms"] for a, b in zip(rows, rows[1:]))
    write_csv(tables, "stream_quality",
              ({"delivery": delivery, "tag": tag, **summarize(rows, config)}
               for (delivery, tag), rows in streams.items()))
    write_csv(tables, "tag_summary",
              ({"tag": tag, "physical_mapping": "unknown", **summarize(rows, config, deltas[tag])}
               for tag, rows in by_tag.items()))

    video_counts = Counter()
    present_counts = Counter()
    for video in videos:
        video_counts[video["delivery"]] += 1
        present_counts[video["delivery"]] += (database.parent / video["file"]).is_file()
    event_types = Counter()
    quality = []
    for row in deliveries:
        tags = delivery_tags[row["delivery"]]
        item = {key: row[key] for key in ("delivery", "delivery_id", "session_id", "session_type",
                                         "notes", "label", "venue")}
        item.update(samples=sum(tags.values()), tag_counts=json.dumps(tags),
                    video_refs=video_counts[row["delivery"]], video_files=present_counts[row["delivery"]])
        try:
            events = json.loads(row["events"])
            if not isinstance(events, list) or any(
                not isinstance(event, dict) or "type" not in event or "point" not in event
                for event in events
            ):
                raise ValueError("Unexpected event format")
            event_types.update(event["type"] for event in events)
            item["event_format"] = "list of type/point objects"
        except (TypeError, ValueError):
            events = []
            item["event_format"] = "missing or unsupported"
        item["events"] = row["events"]
        item["unresolved_event_points"] = sum(
            len(index.get((row["delivery"], event["point"]), ())) != 1 for event in events)
        for marker in MARKERS:
            idx = row[f"{marker}_index"]
            matches = index.get((row["delivery"], idx), ())
            item[f"{marker}_index"] = idx
            item[f"{marker}_matches"] = len(matches)
            item[f"{marker}_event_agrees"] = (
                any(event["type"] == marker and event["point"] == idx for event in events)
                if idx is not None else None
            )
            item[f"{marker}_t_ms"] = matches[0]["t_ms"] if len(matches) == 1 else None
            item[f"{marker}_tag"] = matches[0]["tag"] if len(matches) == 1 else None
        quality.append(item)
    write_csv(tables, "delivery_quality", quality)
    delivery_numbers = {row["delivery"] for row in deliveries}
    dataset = {
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "sha256_before_and_after": before, "integrity_check": integrity,
        "deliveries": len(deliveries), "sample_rows": len(samples), "video_rows": len(videos),
        "streams": len(streams), "multiple_tag_deliveries": sum(len(v) > 1 for v in delivery_tags.values()),
        "duplicate_delivery_idx_excess": sum(len(v) - 1 for v in index.values()),
        "video_files_present": sum(present_counts.values()),
        "deliveries_with_video_files": sum(v > 0 for v in present_counts.values()),
        "notes_nonnull": sum(r["notes"] is not None for r in deliveries),
        "labels_nonnull": sum(r["label"] is not None for r in deliveries),
        "venues_nonnull": sum(r["venue"] is not None for r in deliveries),
        "orphan_samples": sum(r["delivery"] not in delivery_numbers for r in samples),
        **{f"event_{kind}": n for kind, n in sorted(event_types.items())},
    }
    for name in sorted({row["session_type"] for row in deliveries}):
        group = [row for row in quality if row["session_type"] == name]
        dataset[f"{name}_deliveries"] = len(group)
        for marker in MARKERS:
            dataset[f"{name}_{marker}_nonnull"] = sum(row[f"{marker}_index"] is not None for row in group)
            dataset[f"{name}_{marker}_unique_matches"] = sum(row[f"{marker}_matches"] == 1 for row in group)
    write_csv(tables, "dataset_audit", ({"metric": k, "value": v} for k, v in dataset.items()))
    print(f"Audit complete. {len(deliveries)} deliveries, {len(samples)} samples, {len(videos)} video references.")
    return config, database, tables, deliveries, streams, videos, quality


if __name__ == "__main__":
    run()
