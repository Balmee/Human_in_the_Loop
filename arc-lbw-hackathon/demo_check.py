"""Exercise the demo HTTP surface and verify parity with the frozen CLI rehearsal."""
import csv
import hashlib
import json
import math
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

from audit import ROOT
from demo_server import Replay, handler_for


def main():
    files = (ROOT / "outputs/arc_contact_model.json", ROOT.parent / "lbw.sqlite")
    before = [hashlib.sha256(path.read_bytes()).digest() for path in files]
    with (ROOT / "outputs/tables/arc_final_rehearsal.csv").open(newline="", encoding="utf-8") as file:
        expected = {row["delivery_id"]: row for row in csv.DictReader(file)}
    with (ROOT / "outputs/tables/dscm_development_screen.csv").open(newline="", encoding="utf-8") as file:
        movement = {row["delivery_id"]: row for row in csv.DictReader(file)}
    with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(Replay())) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url, timeout=5) as response:
                assert b"Contact review" in response.read()
            with urlopen(f"{url}/api/replay", timeout=5) as response:
                metadata = json.load(response)
            assert len(metadata["deliveries"]) == len(expected)
            assert all(row["label"] != 40 for row in metadata["deliveries"])
            checks = metadata["threshold_checks"]
            frozen = next(row for row in checks["within_session_ordered_blocks"] if row["threshold"] == 65)
            liberal = next(row for row in checks["within_session_ordered_blocks"] if row["threshold"] == 50)
            assert (frozen["correct"], frozen["wrong"], frozen["abstained"]) == (7, 6, 9)
            assert (liberal["correct"], liberal["wrong"], liberal["abstained"]) == (11, 10, 1)
            assert all(row["unscorable"] == 22 for row in checks["held_out_session"])
            assert [row["class"] for row in metadata["geometry_examples"]] == [
                "PREDICTED_BAT_FIRST", "PREDICTED_PAD_FIRST", "UNCERTAIN"]
            for camera in metadata["camera"]:
                excluded = [row for row in camera["frames"] if row["role"] == "contact_excluded"]
                assert [row["frame"] for row in excluded] == [210, 211, 212, 213]
                assert math.isclose(math.sqrt(sum(row["error_px"] ** 2 for row in excluded) / len(excluded)),
                                    camera["contact_rms_px"], rel_tol=1e-8)
            counts = Counter()
            for index, delivery in enumerate(metadata["deliveries"]):
                with urlopen(f"{url}/api/run?index={index}", timeout=5) as response:
                    item = json.load(response)
                prediction = item["prediction"]
                reference = expected[delivery["id"]]
                assert prediction["delivery_id"] == delivery["id"] and item["delivery"] == delivery["label"]
                assert prediction["contact_class"] == reference["contact_class"]
                assert prediction["prototype_result"] == reference["prototype_result"]
                assert prediction["quality_flags"] == json.loads(reference["quality_flags"])
                if reference["bat_first_model_score"]:
                    assert prediction["bat_first_model_score"] == float(reference["bat_first_model_score"])
                    explanation = item["arc_explanation"]
                    assert len(explanation["features"]) == 7
                    logit = explanation["intercept"] + sum(r["effect"] for r in explanation["features"])
                    assert math.isclose(1 / (1 + math.exp(-logit)), prediction["bat_first_model_score"])
                else:
                    assert prediction["bat_first_model_score"] is None
                    assert item["arc_explanation"] is None
                screen = item["dscm"]
                saved = movement[delivery["id"]]
                assert screen["status"] == saved["screen_status"]
                assert len(screen["events"]) == int(saved["candidate_count"])
                assert sum(event["supported_above_position_error"] for event in screen["events"]) == int(
                    saved["supported_candidate_count"])
                assert screen["order"]["classification"] == "UNKNOWN"
                counts[prediction["contact_class"]] += 1
            for query in ("-1", "10000", "not-a-number"):
                try:
                    urlopen(f"{url}/api/run?index={query}", timeout=5).close()
                except HTTPError as exc:
                    assert exc.code == 400
                else:
                    raise AssertionError(f"Invalid selection accepted: {query}")
        finally:
            server.shutdown()
            worker.join()
    assert before == [hashlib.sha256(path.read_bytes()).digest() for path in files]
    print("Verified demo results against the frozen rehearsal:", dict(counts))


def check_live_append():
    fixture = (ROOT / "outputs/showcase_mock_live.jsonl").read_text(encoding="utf-8").splitlines()[0]
    with TemporaryDirectory() as tmp:
        feed = Path(tmp) / "arc-live.jsonl"
        replay = Replay(feed, live=True)
        assert replay.snapshot() == []
        feed.write_text(fixture, encoding="utf-8")
        assert replay.snapshot() == []
        with feed.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        assert len(replay.metadata()["deliveries"]) == 1
        result = replay.run(0)
        assert result["arc_explanation"]["features"]
        assert any(event["supported_above_position_error"] for event in result["dscm"]["events"])
        assert result["dscm"]["order"]["classification"] == "UNKNOWN"
    print("Verified both model views after a complete live JSONL delivery arrived")


if __name__ == "__main__":
    main()
    check_live_append()
