"""Map the supplied Arc SQLite export and replay every delivery without video."""
import json
import sqlite3
from collections import Counter
from contextlib import closing

from audit import ROOT, write_csv
from live_arc import evaluate

FEED_FIELDS = ("speed_mph", "release_t_ms", "bounce_t_ms", "contact_t_ms",
               "pitched_xz_m", "contact_xyz_m", "would_hit_stumps")


def complete(*values):
    return list(values) if all(value is not None for value in values) else None


def replay_snapshot():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    database = (ROOT / config["database"]).resolve(strict=True)
    output = ROOT / config["output"]
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        deliveries = list(conn.execute("SELECT * FROM deliveries ORDER BY delivery"))
        samples = {row["delivery"]: row for row in conn.execute("""
            SELECT delivery, COUNT(*) AS sample_rows, COUNT(DISTINCT tag) AS tags,
                   COUNT(CASE WHEN is_valid_location = 1 AND x IS NOT NULL
                                   AND y IS NOT NULL AND z IS NOT NULL THEN 1 END) AS valid_position_rows,
                   COUNT(CASE WHEN ax IS NOT NULL AND ay IS NOT NULL AND az IS NOT NULL
                              THEN 1 END) AS acceleration_rows,
                   MIN(t_ms) AS first_sample_ms, MAX(t_ms) AS last_sample_ms
            FROM samples GROUP BY delivery
        """)}
        markers = {(row["delivery"], row["idx"]): row["t_ms"] for row in conn.execute("""
            SELECT s.delivery, s.idx, MIN(s.t_ms) AS t_ms
            FROM samples s JOIN deliveries d USING(delivery)
            WHERE s.idx IN (d.release_index, d.bounce_index, d.contact_index)
            GROUP BY s.delivery, s.idx HAVING COUNT(*) = 1
        """)}
    inputs, records = [], []
    counts = Counter()
    for row in deliveries:
        delivery = row["delivery"]
        coverage = samples.get(delivery)
        mapped = {"delivery_id": row["delivery_id"], "speed_mph": row["speed_mph"],
                  **{f"{name}_t_ms": markers.get((delivery, row[f"{name}_index"]))
                     for name in ("release", "bounce", "contact")},
                  "pitched_xz_m": complete(row["pitched_x"], row["pitched_z"]),
                  "contact_xyz_m": complete(row["contact_x"], row["contact_y"], row["contact_z"]),
                  "would_hit_stumps": None}
        available = {f"has_{key}": mapped[key] is not None for key in FEED_FIELDS}
        counts.update(key for key, present in available.items() if present)
        inputs.append(mapped)
        result = evaluate(mapped)
        records.append({"delivery": delivery, **available,
                        "sample_rows": coverage["sample_rows"] if coverage else 0,
                        "sensor_tags": coverage["tags"] if coverage else 0,
                        "valid_position_rows": coverage["valid_position_rows"] if coverage else 0,
                        "acceleration_rows": coverage["acceleration_rows"] if coverage else 0,
                        "sample_span_ms": (coverage["last_sample_ms"] - coverage["first_sample_ms"]
                                           if coverage else None),
                        **{key: json.dumps(value) if isinstance(value, list) else value
                           for key, value in result.items()}})
    with (output / "arc_ball_only_input.jsonl").open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in inputs)
    write_csv(tables, "arc_ball_only_replay", records)
    write_csv(tables, "arc_ball_only_coverage",
              ({"metric": key, "available": counts[f"has_{key}"],
                "missing": len(deliveries) - counts[f"has_{key}"], "deliveries": len(deliveries)}
               for key in FEED_FIELDS))
    return len(records)


if __name__ == "__main__":
    print(f"Replayed {replay_snapshot()} Arc deliveries without video")
