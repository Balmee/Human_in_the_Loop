"""Serve the two Arc contact models in the local judge showcase."""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
from threading import Lock
from urllib.parse import urlsplit

import numpy as np

from arc_ball_camera_probe import virtual_uv
from audit import ROOT
from contact_capture import capture_manifest
from contact_study import metrics, predict
from demo_server import camera_example, movement_review
from directional_sequential_collision import CONTACT_WINDOW_MS
from live_arc import acceleration_config, coordinates, lbw_outcome, number
from replay_arc_sqlite import complete
from video_validation import read_csv


def sqlite_records(path):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only = ON")
        for delivery in db.execute("SELECT * FROM deliveries ORDER BY delivery"):
            number = delivery["delivery"]
            rows = list(db.execute("""SELECT idx, tag, t_ms, x, y, z, is_valid_location, ax, ay, az
                                  FROM samples WHERE delivery=? ORDER BY idx""", (number,)))
            markers = {}
            for name in ("release", "bounce", "contact"):
                matches = [sample for sample in rows if sample["idx"] == delivery[f"{name}_index"]]
                markers[name] = matches[0] if len(matches) == 1 else None
            contact = markers["contact"]
            tag = next((row["tag"] for row in (contact, markers["release"], markers["bounce"]) if row), None)
            samples = [row for row in rows if row["tag"] == tag and row["t_ms"] is not None]
            turf = {event.get("point") for event in json.loads(delivery["events"] or "[]")
                    if isinstance(event, dict) and event.get("type") == "bounce_after"}
            yield dict(delivery_id=delivery["delivery_id"], delivery_number=number,
                       speed_mph=delivery["speed_mph"],
                       **{f"{name}_t_ms": row["t_ms"] if row else None for name, row in markers.items()},
                       pitched_xz_m=complete(delivery["pitched_x"], delivery["pitched_z"]),
                       contact_xyz_m=complete(delivery["contact_x"], delivery["contact_y"], delivery["contact_z"]),
                       would_hit_stumps=None,
                       turf_bounce_t_ms=[s["t_ms"] for s in samples if s["idx"] in turf],
                       acceleration_samples=[dict(t_ms=s["t_ms"], axes=[s["ax"], s["ay"], s["az"]])
                                             for s in samples if None not in (s["ax"], s["ay"], s["az"])],
                       trajectory_samples=[dict(t_ms=s["t_ms"], xyz_m=[s["x"], s["y"], s["z"]],
                                                is_valid_location=True) for s in samples
                                           if s["is_valid_location"] and None not in (s["x"], s["y"], s["z"])])


def read_feed(path, live=False):
    if live and not path.is_file():
        return
    raw = path.read_bytes()
    if live:
        raw = raw[:raw.rfind(b"\n") + 1]
    for line in raw.decode("utf-8-sig").splitlines():
        if line.strip():
            yield json.loads(line)


def valid_positions(samples):
    for sample in samples:
        if sample.get("is_valid_location") is not True:
            continue
        timestamp, xyz = number(sample, "t_ms"), coordinates(sample, "xyz_m", 3)
        if None not in (timestamp, xyz):
            yield dict(t_ms=timestamp, xyz_m=xyz)


def model_results(record, model, capture):
    # Human review labels and event intervals are never model inputs here.
    paired = predict(record, model, capture)
    marker = record.get("contact_t_ms")
    contact_samples = record.get("contact_trajectory_samples") or []
    positions = sorted(valid_positions(record.get("trajectory_samples") or contact_samples),
                       key=lambda s: s["t_ms"])
    contact_positions = valid_positions(contact_samples) if contact_samples else positions
    local = [s for s in contact_positions if marker is not None and abs(s["t_ms"] - marker) <= CONTACT_WINDOW_MS]
    movement = movement_review({}, marker, local, "Arc position samples")
    general_call, special_call = paired["calls"]["frozen"], paired["calls"]["geometry_assisted"]
    would_hit = record.get("would_hit_stumps")
    general = dict(call=general_call, score=paired["score"], lbw_review=lbw_outcome(general_call, would_hit),
                   threshold=model["score_threshold"], version=model["version"], score_calibrated=False)
    special = dict(call=special_call, geometry_status=paired["geometry_status"], version="arc-impact-evidence-v1",
                   lbw_review=lbw_outcome(special_call, would_hit),
                   acceleration=paired["acceleration"], movement=movement,
                   experimental_gate_call=paired["calls"]["clipping_gated_frozen"])
    return general, special, positions


def dashboard_row(record, general, special, positions):
    release, bounce, contact = (record.get(f"{name}_t_ms") for name in ("release", "bounce", "contact"))
    base = next((t for t in (release, bounce, contact) if t is not None), None)
    extent = contact if contact is not None else bounce
    if base is not None:
        positions = [s for s in positions if s["t_ms"] >= base and (extent is None or s["t_ms"] <= extent + 180)]
    step = max(1, (len(positions) + 219) // 220)
    positions = positions[::step] if base is not None else []
    flight = [[s["t_ms"] - base, *s["xyz_m"]] for s in positions]
    pixels = virtual_uv(np.asarray([p[1:] for p in flight])).tolist() if flight else []
    virtual_camera = [[p[0], u, v] for p, (u, v) in zip(flight, pixels, strict=True)
                      if math.isfinite(u) and math.isfinite(v) and 0 <= u <= 960 and 0 <= v <= 360]
    review_radius = 50
    clip_level = acceleration_config()["clip_level"]
    waveform = [[s["t_ms"] - contact, math.hypot(*s["axes"]), max(map(abs, s["axes"])) >= clip_level]
                for s in (record.get("acceleration_samples") or [])
                if contact is not None and abs(s["t_ms"] - contact) <= review_radius]
    waveform.sort(key=lambda s: s[0])
    return dict(id=record["delivery_id"], number=record.get("delivery_number"),
                speed=record.get("speed_mph"), release=release, bounce=bounce, contact=contact,
                stump_projection=record.get("would_hit_stumps"),
                flight=flight, pinhole=virtual_camera, waveform=waveform,
                flight_start=base, generalised=general, specialised=special)


def archived_scores(rows):
    references = {row["delivery_id"]: {"label": row["reviewer_first_contact"]}
                  for row in read_csv(ROOT / "outputs/tables/reviewer_contact_labels.csv")
                  if row["reviewer_disagreement"].lower() != "true"}
    predictions = {row["id"]: {"calls": {"frozen": row["generalised"]["call"],
                   "geometry_assisted": row["specialised"]["call"],
                   "clipping_gated_frozen": row["specialised"]["experimental_gate_call"]}} for row in rows}
    return {name: metrics(list(predictions), predictions, references, rule) for name, rule in
            (("generalised", "frozen"), ("specialised", "geometry_assisted"), ("gate", "clipping_gated_frozen"))}


def payload_for(rows, historical, live=False):
    delivery12 = next((row["id"] for row in rows if row["number"] == 12), None) if historical else None
    ground = [[[x, 0, -4], [x, 0, 2]] for x in range(0, 22, 2)]
    ground.extend([[[0, 0, z], [20, 0, z]] for z in range(-4, 3)])
    camera_grid = virtual_uv(np.asarray(ground).reshape(-1, 3)).reshape(-1, 2, 2).tolist()
    return dict(rows=rows, historical=historical, live=live,
                scores=archived_scores(rows) if historical else None,
                camera_grid=camera_grid, camera_fits={delivery12: camera_example()} if delivery12 else {})


def export_page(payload, output):
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (ROOT / "judge_showcase.html").read_text(encoding="utf-8")
    slot = '<script id="arc-data" type="application/json"></script>'
    if page.count(slot) != 1:
        raise ValueError("Judge showcase requires one embedded replay slot")
    with output.open("x", encoding="utf-8") as file:
        file.write(page.replace(slot, slot.replace("></script>", f">{data}</script>")))


def score_records(records, model, captures):
    rows, seen = [], set()
    for record in records:
        identifier = record["delivery_id"]
        if identifier in seen:
            raise ValueError(f"Duplicate delivery ID {identifier}")
        seen.add(identifier)
        general, special, positions = model_results(record, model, captures.get(identifier, {}))
        rows.append(dashboard_row(record, general, special, positions))
    return rows


def handler_for(snapshot):
    page = (ROOT / "judge_showcase.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/api/showcase":
                try:
                    body = snapshot()
                except (OSError, ValueError, TypeError, KeyError) as error:
                    self.send(400, json.dumps({"error": str(error)}).encode(), "application/json")
                else:
                    self.send(200, body, "application/json")
            else:
                self.send(404, b"Page not found.", "text/plain; charset=utf-8")

    return Handler


def encode_payload(payload):
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()


def watch_feed(path, model, captures):
    lock = Lock()
    signature, cached = None, encode_payload(payload_for([], historical=False, live=True))

    def snapshot():
        nonlocal signature, cached
        with lock:
            try:
                info = path.stat()
            except FileNotFoundError:
                return cached
            current = (info.st_size, info.st_mtime_ns)
            if current != signature:
                rows = score_records(read_feed(path, live=True), model, captures)
                cached = encode_payload(payload_for(rows, historical=False, live=True))
                signature = current
            return cached

    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Normalized Arc JSONL")
    source.add_argument("--sqlite", type=Path, help="New export with the supplied Arc SQLite schema")
    source.add_argument("--live", type=Path, help="Watch an append-only normalized Arc JSONL feed")
    parser.add_argument("--port", type=int, default=8770, help="Local showcase port (default 8770)")
    parser.add_argument("--capture-manifest", type=Path, help="Capture provenance for verified geometry")
    parser.add_argument("--html", type=Path, help="New output path for a standalone dashboard")
    parser.add_argument("--predictions", type=Path, help="New output path for model predictions in JSONL")
    parser.add_argument("--model", choices=("both", "generalised", "specialised"), default="both",
                        help="Models included in the prediction output")
    args = parser.parse_args()
    if args.live and (args.html or args.predictions):
        parser.error("--live serves the dashboard; use --input to export a completed feed")
    historical = args.input is None and args.sqlite is None and args.live is None
    model = json.loads((ROOT / "outputs/arc_contact_model.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    captures = capture_manifest(args.capture_manifest)[0] if args.capture_manifest else {}
    rows = [] if args.live else score_records(read_feed(args.input) if args.input else
                     sqlite_records(args.sqlite or ROOT / config["database"]), model, captures)
    if not rows and not args.live:
        raise ValueError("No deliveries in the selected input")
    if not (args.html or args.predictions):
        if args.live:
            snapshot = watch_feed(args.live, model, captures)
        else:
            body = encode_payload(payload_for(rows, historical))
            snapshot = lambda: body
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(snapshot)) as server:
            print(f"Arc judge showcase ready at http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    if args.html:
        export_page(payload_for(rows, historical), args.html)
    if args.predictions:
        with args.predictions.open("x", encoding="utf-8") as file:
            for row in rows:
                result = dict(delivery_id=row["id"])
                for name in ("generalised", "specialised"):
                    if args.model in ("both", name):
                        result[name] = row[name]
                file.write(json.dumps(result, allow_nan=False) + "\n")
    print(f"Scored {len(rows)} deliveries from {'the historical development replay' if historical else 'the supplied input'}.")


if __name__ == "__main__":
    main()
