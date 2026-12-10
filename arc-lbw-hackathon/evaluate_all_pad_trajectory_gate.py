"""Evaluate the marker-centred trajectory check on all held-out pad calls."""
import json
from pathlib import Path

from audit import ROOT, write_csv
from compare_arc_trajectory import marker_fits
from train_arc_contact import load_training_rows
from video_validation import read_csv

tables = ROOT / "outputs/tables"
checks = read_csv(tables / "five_settings_heldout.csv")
config = json.loads((ROOT / "config.json").read_text())
fits = marker_fits(load_training_rows(), config)
output = []
for row in checks:
    delivery = int(row["delivery"])
    passed = fits[delivery]["trajectory_status"] == "supported_heuristic"
    for setting in ("full_058", "full_065", "reduced_065"):
        call = row[setting]
        guarded = "UNCERTAIN" if call == "PAD_FIRST" and not passed else call
        output.append(dict(protocol=row["protocol"], delivery=delivery, actual=row["actual"],
                           setting=setting, original=call, all_pad_gate=guarded,
                           trajectory_status=fits[delivery]["trajectory_status"]))
write_csv(tables, "heldout_all_pad_trajectory_gate", output)
for protocol in sorted({r["protocol"] for r in output}):
    for setting in ("full_058", "full_065", "reduced_065"):
        rows = [r for r in output if r["protocol"] == protocol and r["setting"] == setting and r["original"]]
        print(protocol, setting, len(rows))
        for key in ("original", "all_pad_gate"):
            print(key, sum(r[key] == r["actual"] for r in rows),
                  sum(r[key] not in (r["actual"], "UNCERTAIN") for r in rows),
                  sum(r[key] == "UNCERTAIN" for r in rows))
        for r in rows:
            if r["original"] == "PAD_FIRST":
                print(r["delivery"], r["actual"], r["all_pad_gate"], r["trajectory_status"])

