"""Serve the frozen Arc model and a local, video-free replay dashboard."""
import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from audit import ROOT
from live_arc import evaluate
from swept_sphere import Volume, predict
from video_validation import read_csv


def threshold_checks(frozen_threshold):
    rows = [row for row in read_csv(ROOT / "outputs/tables/arc_contact_training_checks.csv")
            if row["delivery"] != "40"]
    result = {}
    for protocol in ("within_session_ordered_blocks", "held_out_session"):
        split = [row for row in rows if row["protocol"] == protocol]
        metrics = []
        for percent in range(50, 96):
            threshold = percent / 100
            result_row = dict(threshold=percent, correct=0, wrong=0, abstained=0,
                              unscorable=0, bat_called_pad=0, total=len(split))
            for row in split:
                score = row["bat_first_model_score"]
                if row["fold_status"] != "scored":
                    result_row["unscorable"] += 1
                    continue
                score = float(score) if score else None
                call = ("BAT_FIRST" if score is not None and score >= threshold else
                        "PAD_FIRST" if score is not None and score <= 1 - threshold else "UNCERTAIN")
                if threshold == frozen_threshold and call != row["prediction"]:
                    raise ValueError("Frozen threshold must reproduce the saved split predictions")
                if call == "UNCERTAIN":
                    result_row["abstained"] += 1
                elif call == row["actual"]:
                    result_row["correct"] += 1
                else:
                    result_row["wrong"] += 1
                    result_row["bat_called_pad"] += row["actual"] == "BAT_FIRST" and call == "PAD_FIRST"
            metrics.append(result_row)
        result[protocol] = metrics
    return result


def geometry_examples():
    ball = Volume((0, .68, 0), (2, .6, 0), .036)
    bat = Volume((.75, .85, -.30), (.75, .40, .45), .11)
    pad = Volume((1.40, .64, 0), (1.40, .64, 0), .15)
    clear_bat = Volume((.75, .85, -.48), (.75, .60, -.46), .11)
    close_bat = Volume((1.35, .70, -.10), (1.35, .60, .02), .11)
    rows = []
    for label, blade in (("Moving bat first", bat), ("Pad first, blade clear", clear_bat),
                         ("Overlapping contact bounds", close_bat)):
        volumes = {"ball": ball, "bat": blade, "pad": pad}
        decision = predict(ball, blade, pad, 40, .03, 1)
        rows.append({"name": label, **decision,
                     "volumes": {key: asdict(volume) for key, volume in volumes.items()}})
    return rows


class Replay:
    def __init__(self, input_path=None):
        self.model = json.loads((ROOT / "outputs/arc_contact_model.json").read_text(encoding="utf-8"))
        self.database = None
        if input_path is None:
            config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
            self.database = (ROOT / config["database"]).resolve(strict=True)
            input_path = ROOT / "outputs/arc_ball_only_input.jsonl"
        with input_path.open(encoding="utf-8-sig") as file:
            records = [json.loads(line) for line in file if line.strip()]
        self.labels = {}
        if self.database:
            with closing(self.connect()) as conn:
                self.labels = dict(conn.execute("SELECT delivery_id, delivery FROM deliveries"))
        self.records = [row for row in records if self.labels.get(row["delivery_id"]) != 40 and
                        row["delivery_id"] != "6b1945cc70d8aa6ffa277252"]
        if not self.records or len({r["delivery_id"] for r in self.records}) != len(self.records):
            raise ValueError("The replay needs at least one delivery and unique delivery IDs")

    def connect(self):
        return sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)

    def metadata(self):
        return {"source": "Arc SQLite replay" if self.database else "Arc JSONL replay",
                "version": self.model["version"], "threshold": self.model["score_threshold"],
                "threshold_checks": threshold_checks(self.model["score_threshold"]),
                "geometry_examples": geometry_examples(),
                "deliveries": [{"id": row["delivery_id"], "label": self.labels.get(row["delivery_id"], i + 1)}
                               for i, row in enumerate(self.records)]}

    def run(self, index):
        record = self.records[index]
        prediction = evaluate(record, self.model)
        delivery = self.labels.get(record["delivery_id"])
        points = []
        if delivery is not None and record.get("release_t_ms") is not None:
            release = record["release_t_ms"]
            end = record.get("contact_t_ms") or record.get("bounce_t_ms") or release + 1400
            with closing(self.connect()) as conn:
                raw = list(conn.execute("""
                    SELECT t_ms, x, y, z FROM samples
                    WHERE delivery = ? AND t_ms BETWEEN ? AND ? AND is_valid_location = 1
                      AND x IS NOT NULL AND y IS NOT NULL AND z IS NOT NULL
                    ORDER BY t_ms, idx
                """, (delivery, release, max(release, end) + 180)))
            step = max(1, (len(raw) + 249) // 250)
            points = [[round(time - release, 2), x, y, z] for time, x, y, z in raw[::step]]
        return {"index": index, "delivery": delivery if delivery is not None else index + 1,
                "prediction": prediction, "positions": points}


def export_replay(replay, destination):
    data = {"metadata": replay.metadata(),
            "results": [replay.run(i) for i in range(len(replay.records))]}
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (ROOT / "demo.html").read_text(encoding="utf-8-sig")
    marker = '<script id="replay-data" type="application/json"></script>'
    if page.count(marker) != 1:
        raise ValueError("Demo page needs one embedded replay slot")
    embedded = marker.replace("></script>", f">{encoded}</script>")
    destination.write_text(page.replace(marker, embedded), encoding="utf-8")


def handler_for(replay):
    page = (ROOT / "demo.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, content_type="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif url.path == "/api/replay":
                self.send(200, replay.metadata())
            elif url.path == "/api/run":
                try:
                    index = int(parse_qs(url.query)["index"][0])
                    if not 0 <= index < len(replay.records):
                        raise IndexError
                    result = replay.run(index)
                    self.send(200, result)
                except (KeyError, IndexError):
                    self.send(400, {"error": "Select a delivery within the replay."})
                except (ValueError, TypeError) as error:
                    self.send(400, {"error": str(error)})
            else:
                self.send(404, {"error": "Page not found."})

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Optional normalized Arc JSONL for replay")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", type=Path, help="Write a standalone replay and exit")
    args = parser.parse_args()
    replay = Replay(args.input)
    if args.export:
        export_replay(replay, args.export)
        print(f"Exported {len(replay.records)} model results to {args.export}", flush=True)
        raise SystemExit(0)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(replay)) as server:
        print(f"Arc demo ready at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
