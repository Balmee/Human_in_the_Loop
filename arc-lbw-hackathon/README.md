# Arc LBW hackathon

From the repository root in PowerShell, with Python 3.13 and FFmpeg and FFprobe on PATH:

```powershell
python -m venv arc-lbw-hackathon/.venv
arc-lbw-hackathon/.venv/Scripts/python.exe -m pip install -r arc-lbw-hackathon/requirements.txt
arc-lbw-hackathon/.venv/Scripts/python.exe arc-lbw-hackathon/prototype.py --delivery 38
```

Run `python arc-lbw-hackathon/audit.py` for the standard-library-only audit. The scripts
read the database specified in `config.json` using a SQLite read-only URI and query-only
mode. The audit compares SHA-256 before and after the SQLite reads. Generated files go to
`outputs/`. Paths in the configuration are relative to this project folder. The database and
video source paths follow the repository layout. Keep source data local.

Use `--skip-video` to reuse the existing annotation file and skip FFmpeg and FFprobe. The
video workflow creates contact sheets and initializes annotations once so a rerun preserves
manual edits. An annotation should record its source and confidence. Delivery annotations
appear in the evidence CSV as context and are never used in the detector. Match verified contact
times explicitly before using annotations to assess a specific candidate event.

Pass `--arc-json path/to/results.json` to join Arc output by delivery ID. The input is a JSON
array with one object per delivery containing `delivery_id`, boolean `would_hit_stumps`, and
optional `trajectory_confidence`. The dataset contains no separate stump prediction, so the
default run leaves those fields blank. The supplied prototype always abstains on contact
order. The rules function can evaluate independently supplied contact results in code.

For the demo, select delivery 38 and compare event 1 with later candidate windows. Open the
acceleration and trajectory PNGs in `outputs/figures/`, look up delivery 38 in
`outputs/tables/event_features.csv` and `decisions.csv`, and compare the tracker event marker,
rail warning, fitted motion, and contact abstention. Use `outputs/runtime.json` for the detector
configuration and dependency versions recorded for the run.

## Video verification

After generating the sensor candidates, run the video verification checkpoint from
the repository root:

```powershell
arc-lbw-hackathon/.venv/Scripts/python.exe arc-lbw-hackathon/video_validation.py --delivery 38
```

This inventories all clips and generates consecutive-frame contact sheets for the
selected delivery's in-range phone windows. Repeat `--delivery` for more deliveries,
or omit it to extract all in-range windows. Use `--reuse-audit` to skip metadata
probing and frame counting on subsequent runs. Frame estimates use average FPS and
metadata starts. Confirm timing against a visible independent sync landmark before
assigning any sensor-clock contact times.

Record human observations in `outputs/tables/video_annotations.csv`, including the
camera, original frame range, source, annotator and confidence. Set
`alignment_verified` to `true` only once the source timing has been checked. Record
ambiguous footage as `AMBIGUOUS` and unreviewed footage as `UNAVAILABLE`.
Rerun video verification to update `sensor_video_comparison.csv`. Automated CV output
has a separate field. Multiple cameras can describe the same sensor event, so count
unique deliveries or event keys when summarizing coverage.

Use `python arc-lbw-hackathon/native_review.py 38 bounce` for consecutive native frames
from both phones with decoded presentation timestamps. For a contact crop, pass
`contact --camera iphone17 --crop 460 420 530 530 --before 9 --after 4` in place of
`bounce`. Record the frame interval and evidence source. Set `visual_verified` only
when the footage resolves the contact label. Timing eligibility still requires a
verified sensor-clock mapping and a first-contact timestamp. Refresh the comparison
tables with `video_validation.py --reuse-audit --compare-only`.
