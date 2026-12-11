# Human in the Loop — Arc LBW hackathon

This cricket research prototype brings together Arc ball-tracking data, accelerometer
readings and synchronized phone video to review leg-before-wicket (LBW) evidence.
It finds candidate impacts, summarizes the ball's motion around contact and lets
a reviewer inspect the evidence for bat-first or pad-first contact. The experimental
contact model can abstain when the evidence is insufficient. Stump projection is
reported separately when the input provides it.

## Judge showcase quick start

Download and extract this repository, then open a terminal in the extracted
folder (the one containing this README). For a browser-only walkthrough of the
historical deliveries, open `arc-judge-replay.html` locally.
[Saved judge replay](arc-judge-replay.html)

To run the interactive Python server, follow the [Python 3.13 setup](#install-the-python-tools)
below through the `pip install` step. For the full historical showcase, place
the separately supplied `lbw.sqlite` snapshot beside this README. Then run
`python arc-lbw-hackathon/judge_showcase.py` with the virtual environment active,
or use its interpreter directly in PowerShell.

```powershell
& $lbwPython arc-lbw-hackathon/judge_showcase.py
```

If you only have the repository download, start the showcase with the bundled
three-delivery sample feed.

```powershell
& $lbwPython arc-lbw-hackathon/judge_showcase.py --input arc-lbw-hackathon/outputs/showcase_mock_live.jsonl
```

On macOS or Linux, use `arc-lbw-hackathon/.venv/bin/python` in place of
`& $lbwPython`. Open the local showcase in your browser, select a delivery to
compare the two models, and press `Ctrl+C` in the terminal when finished. Both
server modes run without FFmpeg or the video clips. [Local judge showcase](http://127.0.0.1:8770/)

## Open the demo

Open the saved [browser replay](arc-lbw-hackathon/outputs/arc-contact-demo.html)
from your local checkout and select a delivery or press **Play**. The Arc
classifier view shows what each input contributed to the score. The Directional
Sequential Collision Model (DSCM) view shows velocity changes around the contact
marker and the error bound each must exceed. The delivery 12 pinhole example
compares projected Arc positions with observed ball centres in both phone views.
The replay has everything it needs in the HTML file.

## Install the Python tools

Use Python 3.13. From the repository root in PowerShell, create a virtual
environment and install the requirements.

```powershell
python -m venv arc-lbw-hackathon/.venv
$lbwPython = ".\arc-lbw-hackathon\.venv\Scripts\python.exe"
& $lbwPython -m pip install -r arc-lbw-hackathon/requirements.txt
```

On macOS or Linux, use `python3.13` to create the environment and
`arc-lbw-hackathon/.venv/bin/python` to run pip and the scripts below.

For video workflows, install FFmpeg separately and put both `ffmpeg` and
`ffprobe` on your `PATH`. On Windows, add the build's `bin` directory to
`PATH` and reopen your terminal. [FFmpeg downloads](https://ffmpeg.org/download.html)

```powershell
ffmpeg -version
ffprobe -version
```

## Run the project

**Run a local dashboard from the included sample data.** From the repository
root, use the virtual environment you created above.

```powershell
& $lbwPython arc-lbw-hackathon/demo_server.py --input arc-lbw-hackathon/outputs/arc_ball_only_input.jsonl
```

Open [the local dashboard](http://127.0.0.1:8765/) and select a delivery.
This mode uses the saved JSONL summary and displays its tracking markers. Use
the saved browser replay above for the historical movement fits or rehearse both
views with the included mock feed.

```powershell
& $lbwPython arc-lbw-hackathon/demo_server.py --live arc-lbw-hackathon/outputs/showcase_mock_live.jsonl --mock
```

For the live session, point the server at the normalized JSONL feed.

```powershell
& $lbwPython arc-lbw-hackathon/demo_server.py --live arc-live.jsonl
```

The page follows the newest complete delivery as lines arrive. Both model views
use the selected delivery. Include same-clock contact-window samples for DSCM.
Press `Ctrl+C` in the terminal to stop the server. [Live feed fields](arc-lbw-hackathon/README.md#live-model-views)

**Run the historical dataset analysis.** Get the supplied `lbw.sqlite` snapshot
and, for video review, the `lbw-videos/` directory. Place them at the repository
root and preserve the clip filenames referenced by the database. Both are ignored
by Git and need to be supplied separately. The analysis reads the snapshot through
the database path in `arc-lbw-hackathon/config.json` and writes tables and figures
under `arc-lbw-hackathon/outputs/`.

```powershell
& $lbwPython arc-lbw-hackathon/audit.py
& $lbwPython arc-lbw-hackathon/prototype.py --skip-video --delivery 38
```

With the clips and FFmpeg installed, run `prototype.py` without `--skip-video`
to extract video evidence, then run the frame-level verification.

```powershell
& $lbwPython arc-lbw-hackathon/video_validation.py --delivery 38
```

With the snapshot in place, run `demo_server.py` without `--input` to see the
historical replay with raw trajectories. Run `demo_check.py` to compare the
dashboard predictions to the saved rehearsal, or `submission_check.py` for a
synthetic live-interface and geometry check that needs no snapshot.

See the [project guide](arc-lbw-hackathon/README.md) for the Arc JSONL format,
model options and stereo review workflow. The
[final report](arc-lbw-hackathon/FINAL_REPORT.md) covers the prototype results
and limitations.

## Lord's net 2 dataset (9 December 2026)

Times are Unix milliseconds (UTC). Positions are metres, `y` is height. The accelerometer reads
about 0.125 per g and clips at ±1.99 per axis. Video paths are relative to this folder and the
clips are synced to the tracking clock. Floats below are rounded and long values cut short.

### catches.sqlite

Catching practice. Site frame: `x` runs along the nets, the catcher is at `x ≈ 0`.

**`catches`**: one row per catch. `label` is the call shouted in the nets (`catch`, `bounce`,
`unsure`) or NULL if none was heard; `label_source` says which phone heard it; `call_*` are the
transcribed audio. Video columns are NULL when that camera was not recording.

| catch | throw_t_ms | label | label_source | call_pixel | call_iphone17 | call_iphone15 | video_iphone15 | video_iphone17 | video_pixel |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1796819243670.212 | NULL | NULL | NULL | NULL | NULL | NULL | NULL | NULL |
| 2 | 1796819287500.212 | NULL | NULL | NULL | NULL | NULL | NULL | NULL | NULL |
| 3 | 1796819309440.212 | NULL | NULL | NULL | NULL | NULL | NULL | NULL | NULL |
| 4 | 1796819315800.212 | NULL | NULL | NULL | NULL | NULL | NULL | NULL | NULL |
| 5 | 1796819319650.212 | NULL | NULL | NULL | NULL | NULL | NULL | NULL | NULL |

**`samples`**: raw tag readings, joined on `catch`. A catch runs from 1 s before its throw to
1 s before the next throw.

| catch | t_ms | t_nano | seq | is_valid_location | variance | x | y | z | ax | ay | az | mag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1796819242674.566 | 1796819242674566049 | 125 | 1 | 1.014 | 5.172 | 0.572 | 6.922 | -0.273 | 0.109 | 0.094 | 0.309 |
| 1 | 1796819242679.327 | 1796819242679326709 | 126 | 1 | 0.923 | 4.929 | 0.580 | 6.849 | -0.281 | 0.109 | 0.109 | 0.321 |
| 1 | 1796819242684.775 | 1796819242684775359 | 127 | 1 | 1.127 | 5.030 | 0.608 | 6.798 | -0.289 | 0.094 | 0.117 | 0.326 |
| 1 | 1796819242689.527 | 1796819242689527259 | 128 | 1 | 1.035 | 5.140 | 0.686 | 6.821 | -0.297 | 0.094 | 0.117 | 0.333 |
| 1 | 1796819242700.181 | 1796819242700181394 | 130 | 1 | 0.866 | 5.207 | 0.572 | 7.026 | -0.297 | 0.133 | 0.133 | 0.351 |

### lbw.sqlite

Balls bowled at a batter: sessions of type `pad` (mostly onto the pads) and `batpad`. Pitch frame:
`x` along the pitch, stumps at `x = 0`, `z` lateral.

**`deliveries`**: one row per ball. `notes` holds the few coach notes that were saved;
`*_index` point into `samples.idx`; `events` lists every tracked event with its sample index.
The test set also has 11 deliveries from other nets (`session_type = 'extra'`, numbers 77 to 87),
labelled from video as `pad_hit` or `defensive` in `label`, with `venue` set. They have tracking
only, no video. `label` and `venue` are NULL for the Lord's net 2 sessions.

| delivery | delivery_id | session_id | session_type | created_at | speed_mph | wicket | wicket_type | notes | release_index | bounce_index | contact_index | events | pitched_x | pitched_z | contact_x | contact_y | contact_z | label | venue |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6b1940ad70d8aa6ffa2742e0 | 6b193fbf70d8aa6ffa273a58 | pad | 2026-12-09 11:51:09.584000 | 31.570 | 0 | NULL | NULL | 107 | 300 | 402 | [{"type": "release", "point": 107}, {"ty… | 6.700 | -0.810 | 2.150 | 1.030 | -1.150 | NULL | NULL |
| 3 | 6b1941db70d8aa6ffa274eca | 6b193fbf70d8aa6ffa273a58 | pad | 2026-12-09 11:56:11.753000 | 44.210 | 0 | NULL | NULL | 151 | 243 | 308 | [{"type": "release", "point": 151}, {"ty… | 7.890 | -0.080 | 2.200 | 0.740 | -0.320 | NULL | NULL |
| 4 | 6b19429a70d8aa6ffa2754a1 | 6b19424d70d8aa6ffa2751cc | pad | 2026-12-09 11:59:23.059000 | 32.890 | 0 | NULL | NULL | 106 | 338 | 362 | [{"type": "release", "point": 106}, {"ty… | 2.680 | -0.220 | 2.030 | 0.460 | -0.220 | NULL | NULL |
| 5 | 6b1942ad70d8aa6ffa2755d6 | 6b19424d70d8aa6ffa2751cc | pad | 2026-12-09 11:59:41.617000 | 53.520 | 0 | NULL | NULL | 150 | NULL | 298 | [{"type": "release", "point": 150}, {"ty… | NULL | NULL | 2.180 | 0.850 | -0.100 | NULL | NULL |
| 6 | 6b1942dc70d8aa6ffa2757df | 6b19424d70d8aa6ffa2751cc | pad | 2026-12-09 12:00:28.404000 | 51.930 | 0 | NULL | NULL | 148 | NULL | NULL | [{"type": "release", "point": 148}, {"ty… | NULL | NULL | NULL | NULL | NULL | NULL | NULL |

**`samples`**: raw tag readings, joined on `delivery`, ordered by `idx`.

| delivery | idx | tag | t_ms | t_nano | seq | is_valid_location | variance | x | y | z | ax | ay | az | mag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0011ce000001c561 | 1796816983696.122 | 1796816983696122368 | 22 | 1 | 1.374 | 20.834 | 1.215 | 1.694 | 0.016 | 0.414 | 0.227 | 0.472 |
| 1 | 1 | 0011ce000001c561 | 1796816983703.099 | 1796816983703099136 | 23 | 1 | 1.232 | 20.703 | 1.308 | 1.983 | 0.016 | 0.406 | 0.234 | 0.469 |
| 1 | 2 | 0011ce000001c561 | 1796816983706.266 | 1796816983706265600 | 24 | 1 | 1.352 | 20.812 | 1.306 | 1.786 | 0.023 | 0.398 | 0.234 | 0.463 |
| 1 | 3 | 0011ce000001c561 | 1796816983712.406 | 1796816983712405504 | 25 | 1 | 1.184 | 20.652 | 1.345 | 1.982 | 0.031 | 0.391 | 0.234 | 0.457 |
| 1 | 4 | 0011ce000001c561 | 1796816983717.416 | 1796816983717415936 | 26 | 1 | 1.196 | 20.728 | 1.275 | 1.895 | 0.031 | 0.383 | 0.234 | 0.450 |

**`videos`**: one row per clip. `iphone15` (side-on) and `iphone17` clips cover the ball plus
1.5 s either side; `clip_start_t_ms` is the tracking time of their first frame.
`app_behind_bowler` is the app's untrimmed recording; the ball starts `app_delivery_start_s` in.

| delivery | camera | file | clip_start_t_ms | app_delivery_start_s | app_video_start_t_ms |
|---|---|---|---|---|---|
| 3 | app_behind_bowler | lbw-videos/6b1941db70d8aa6ffa274eca_app_… | NULL | 2.760 | 1796817364500.000 |
| 3 | iphone15 | lbw-videos/6b1941db70d8aa6ffa274eca_ipho… | 1796817364651.906 | NULL | NULL |
| 4 | app_behind_bowler | lbw-videos/6b19429a70d8aa6ffa2754a1_app_… | NULL | 4.280 | 1796817554583.000 |
| 4 | iphone15 | lbw-videos/6b19429a70d8aa6ffa2754a1_ipho… | 1796817556746.923 | NULL | NULL |
| 4 | iphone17 | lbw-videos/6b19429a70d8aa6ffa2754a1_ipho… | 1796817556746.923 | NULL | NULL |
