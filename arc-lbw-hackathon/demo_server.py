"""Serve the frozen Arc model and a local, video-free replay dashboard."""
import argparse
import base64
import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from arc_ball_camera_probe import fit_camera
from audit import ROOT
from compare_live_settings import predict as predict_settings
from directional_sequential_collision import (
    CONTACT_WINDOW_MS, POSITION_ERROR_M, classify_contact_order, corroborate_events,
    detect_candidate_events, sqlite_contact_samples,
)
from live_arc import contact_features, coordinates, evaluate, logit_contributions, number
from swept_sphere import Volume, predict
from video_validation import read_csv

MEDIA = {
    "delivery12_pinhole_flight.gif": "image/gif",
    "delivery12_pinhole_contact.png": "image/png",
    "bat_pad_dual_38.jpg": "image/jpeg",
}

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


def camera_example():
    tables = ROOT / "outputs/tables"
    pairs = read_csv(tables / "delivery_12_arc_camera_pairs.csv")
    result = []
    for probe in read_csv(tables / "delivery_12_arc_camera_probe.csv"):
        rows = [row for row in pairs if row["camera"] == probe["camera"]]
        world = np.array([json.loads(row["paired_arc_point_m"]) for row in rows])
        pixels = np.array([[float(row["pixel_u"]), float(row["pixel_v"])] for row in rows])
        fit = [row["fit_role"] == "train" for row in rows]
        homogeneous = np.c_[world, np.ones(len(world))] @ fit_camera(world[fit], pixels[fit]).T
        projected = homogeneous[:, :2] / homogeneous[:, 2:]
        result.append({"camera": probe["camera"],
                       "fit_rms_px": float(probe["fit_rms_px"]),
                       "held_out_rms_px": float(probe["held_out_precontact_rms_px"]),
                       "contact_rms_px": float(probe["excluded_contact_sequence_rms_px"]),
                       "frames": [
                           {"frame": int(row["frame"]), "role": row["fit_role"],
                            "observed": observed.tolist(), "projected": prediction.tolist(),
                            "error_px": float(np.linalg.norm(prediction - observed))}
                           for row, observed, prediction in zip(rows, pixels, projected, strict=True)
                       ]})
    return result


def movement_review(record, anchor, samples, source):
    screen = detect_candidate_events(samples)
    contacts = record.get("dscm_geometry_events")
    order = {"classification": "UNKNOWN", "reason": "two_verified_geometry_contacts_required"}
    agreement = "UNKNOWN"
    if (isinstance(contacts, list) and len(contacts) == 2 and
            all(isinstance(event, dict) and event.get("shared_clock_verified") is True and
                event.get("contact") in ("BAT", "PAD") and
                all(type(event.get(key)) in (int, float) and math.isfinite(event[key])
                    for key in ("time_ms", "time_error_ms")) for event in contacts) and
            contacts[0]["contact"] != contacts[1]["contact"]):
        order = classify_contact_order(contacts)
        agreement = corroborate_events(screen["candidate_events"], contacts)
    return {"source": source, "status": screen["status"], "samples": screen["valid_samples"],
            "position_error_m": POSITION_ERROR_M, "order": order, "agreement": agreement,
            "events": [{**event, "offset_ms": event["time_ms"] - anchor}
                       for event in screen["candidate_events"]]}


class Replay:
    def __init__(self, input_path=None, live=False, mock=False):
        self.model = json.loads((ROOT / "outputs/arc_contact_model.json").read_text(encoding="utf-8"))
        self.bundle = json.loads((ROOT / "outputs/live_comparison_models.json").read_text())
        self.live = live
        self.mock = mock
        self.input_path = input_path
        self.database = None
        if input_path is None:
            config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
            self.database = (ROOT / config["database"]).resolve(strict=True)
            input_path = ROOT / "outputs/arc_ball_only_input.jsonl"
        self.labels = {}
        self.contact_indices = {}
        if self.database:
            with closing(self.connect()) as conn:
                for identifier, delivery, contact_index in conn.execute(
                        "SELECT delivery_id, delivery, contact_index FROM deliveries"):
                    self.labels[identifier] = delivery
                    self.contact_indices[delivery] = contact_index
        self.paired = {}
        if self.database:
            path = ROOT / "outputs/historical_trajectory_paired_predictions.jsonl"
            self.paired = {r["delivery_id"]: r for r in map(json.loads, path.read_text().splitlines())}
        self.records = [] if live else self.read_records(input_path)
        self.checks = threshold_checks(self.model["score_threshold"])
        self.heldout = json.loads((ROOT / "outputs/five_settings_heldout_summary.json").read_text())
        self.camera = camera_example()
        self.dscm_development = json.loads((ROOT / "outputs/directional_sequential_model.json")
                                           .read_text(encoding="utf-8"))
        self.delivery57 = next((row for row in read_csv(ROOT / "outputs/tables/five_settings_heldout.csv")
                               if row["protocol"] == "within_session_ordered_blocks"
                               and row["delivery"] == "57"), None)

    def read_records(self, path):
        if self.live and not path.exists():
            return []
        raw = path.read_text(encoding="utf-8-sig")
        if self.live:
            # The writer completes a delivery by appending its newline.
            raw = raw[:raw.rfind("\n") + 1]
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not self.live:
            rows = [r for r in rows if r["delivery_id"] != "6b1945cc70d8aa6ffa277252"]
        if len({r["delivery_id"] for r in rows}) != len(rows) or (not rows and not self.live):
            raise ValueError("Expected unique delivery IDs and at least one delivery in a replay")
        return rows

    def snapshot(self):
        return self.read_records(self.input_path) if self.live else self.records

    def connect(self):
        return sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)

    def metadata(self):
        return {"source": "Mock live · historical Arc" if self.mock else
                "Live Arc feed" if self.live else "Arc SQLite replay" if self.database else "Arc JSONL replay",
                "live": self.live,
                "version": self.model["version"], "threshold": self.model["score_threshold"],
                "threshold_checks": self.checks, "heldout": self.heldout,
                "delivery57": self.delivery57,
                "camera": self.camera, "dscm_development": self.dscm_development,
                "geometry_examples": geometry_examples(),
                "deliveries": [{"id": row["delivery_id"], "label": self.display_label(row, i)}
                               for i, row in enumerate(self.snapshot())]}

    def display_label(self, record, index):
        return self.labels.get(record["delivery_id"], record.get("replay_delivery", index + 1)
                               if self.mock else index + 1)

    def run(self, index):
        record = self.snapshot()[index]
        prediction = evaluate(record, self.model)
        explanation = None
        if prediction["bat_first_model_score"] is not None:
            features = contact_features(record)
            contributions = logit_contributions(features, self.model)
            explanation = {"intercept": self.model["intercept"],
                           "features": [{"name": name, "value": feature, "effect": effect}
                                        for name, feature, effect in
                                        zip(self.model["features"], features, contributions, strict=True)]}
        delivery = self.labels.get(record["delivery_id"])
        anchor = prediction["tracked_contact_t_ms"]
        contact_samples = []
        motion_source = "Arc contact-window samples"
        if delivery is not None:
            motion_source = "SQLite · contact marker's ball tag"
            with closing(self.connect()) as conn:
                anchor, contact_samples = sqlite_contact_samples(conn, delivery, self.contact_indices[delivery])
        elif anchor is not None:
            raw_contact = record.get("contact_trajectory_samples")
            if not raw_contact:
                raw_contact = record.get("trajectory_samples") or []
                motion_source = "Arc full trajectory · contact window"
            for sample in raw_contact:
                t = number(sample, "t_ms")
                xyz = coordinates(sample, "xyz_m", 3)
                if (sample.get("is_valid_location") is True and t is not None and xyz is not None and
                        abs(t - anchor) <= CONTACT_WINDOW_MS):
                    contact_samples.append({"t_ms": t, "xyz_m": xyz})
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
        elif record.get("release_t_ms") is not None:
            samples = record.get("trajectory_samples") or record.get("contact_trajectory_samples") or []
            points = [[s["t_ms"] - record["release_t_ms"], *s["xyz_m"]]
                      for s in sorted(samples, key=lambda s: s["t_ms"])
                      if s.get("is_valid_location") is True and s.get("xyz_m") is not None]
        paired = self.paired.get(record["delivery_id"]) or predict_settings(record, self.bundle)
        return {"index": index, "delivery": self.display_label(record, index),
                "prediction": prediction, "positions": points, "paired": paired,
                "arc_explanation": explanation,
                "dscm": movement_review(record, anchor, contact_samples, motion_source)}


def export_replay(replay, destination):
    data = {"metadata": replay.metadata(),
            "results": [replay.run(i) for i in range(len(replay.records))]}
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (ROOT / "demo.html").read_text(encoding="utf-8-sig")
    marker = '<script id="replay-data" type="application/json"></script>'
    if page.count(marker) != 1:
        raise ValueError("Demo page needs one embedded replay slot")
    embedded = marker.replace("></script>", f">{encoded}</script>")
    for name, content_type in MEDIA.items():
        image = base64.b64encode((ROOT / "outputs/figures" / name).read_bytes()).decode("ascii")
        page = page.replace(f'src="figures/{name}"', f'src="data:{content_type};base64,{image}"')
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
                try:
                    self.send(200, replay.metadata())
                except (ValueError, KeyError, OSError) as error:
                    self.send(400, {"error": str(error)})
            elif url.path == "/api/run":
                try:
                    index = int(parse_qs(url.query)["index"][0])
                    if index < 0:
                        raise IndexError
                    result = replay.run(index)
                    self.send(200, result)
                except (KeyError, IndexError):
                    self.send(400, {"error": "Select a delivery within the replay."})
                except (ValueError, TypeError) as error:
                    self.send(400, {"error": str(error)})
            elif url.path.startswith("/figures/") and url.path[9:] in MEDIA:
                name = url.path[9:]
                asset = ROOT / "outputs/figures" / name
                self.send(200, asset.read_bytes(), MEDIA[name])
            else:
                self.send(404, {"error": "Page not found."})

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Optional normalized Arc JSONL for replay")
    parser.add_argument("--live", type=Path, help="Watch an append-only normalized Arc JSONL feed")
    parser.add_argument("--mock", action="store_true", help="Label the live feed as a historical rehearsal")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", type=Path, help="Write a standalone replay and exit")
    args = parser.parse_args()
    if args.live and (args.input or args.export):
        parser.error("--live requires the server and cannot be combined with --input")
    if args.mock and not args.live:
        parser.error("--mock requires --live")
    replay = Replay(args.live or args.input, live=args.live is not None, mock=args.mock)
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
