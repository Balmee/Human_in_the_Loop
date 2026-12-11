# Arc LBW hackathon

See the [repository README](../README.md) for the project overview, Python and
FFmpeg installation, and a quick start with the included sample data. Run the
commands in this guide from the repository root using the virtual environment's
Python interpreter.

See [Real-match LBW checkpoints](REAL_MATCH_PLAN.md) for the 11 December Arc
validation plan and moving-mesh collision design. On receipt, point the inventory
tool at the frozen raw-data directory and a separate output directory:

```powershell
python arc-lbw-hackathon/intake.py path/to/raw arc-lbw-hackathon/outputs/real_match
```

For an Arc-only replay, run `python arc-lbw-hackathon/live_arc.py --replay`.
The live adapter reads one normalized JSON object per line from stdin or an
optional file argument. Example input:

```json
{"delivery_id":"example","speed_mph":52,"bounce_t_ms":1000,"contact_t_ms":1130,"contact_xyz_m":[1.8,0.6,0.1],"would_hit_stumps":true}
```

Only the ID is required. Times must share a millisecond clock, and coordinates are
in metres. Adapt Arc's actual feed to this shape after intake. The adapter emits
an evidence record per delivery and currently abstains on contact order.

Enable the experimental fitted model explicitly:

```powershell
python arc-lbw-hackathon/live_arc.py --model arc-lbw-hackathon/outputs/arc_contact_model.json path/to/arc-input.jsonl
```

Run `train_arc_contact.py` to reproduce the development fit and grouped checks.
The model requires speed, bounce and tracked-contact times, bounce coordinates
and contact coordinates. It abstains for missing or invalid inputs and for
scores strictly between 0.35 and 0.65. The score is uncalibrated.
The live result now labels the source and calibration status. Do not use the
ball-only score as calibrated confidence; the session data cannot calibrate it.
Omitting `--model` runs the evidence-only baseline.

See the [model decision and benchmark results](REAL_MATCH_PLAN.md#model-decision-for-the-current-arc-feed)
for why the demo uses the saved model and which results still need live validation.

To map and replay the supplied SQLite snapshot with zero video inputs, run:

```powershell
python arc-lbw-hackathon/replay_arc_sqlite.py
python arc-lbw-hackathon/live_arc.py arc-lbw-hackathon/outputs/arc_ball_only_input.jsonl
```

The mapper takes speed and impact coordinates from `deliveries` and resolves
release, bounce and generic contact times by uniquely joining each marker index
to `samples.idx` within the delivery. Pitched coordinates give x and z.
Contact coordinates give x, y and z. Raw position and acceleration sample counts
describe input coverage. The normalized summary input uses the tracked markers
and coordinates, with no raw waveform classification. The export has no dedicated
stump projection, so that field is absent from the available-data count.
See [per-delivery replay](outputs/tables/arc_ball_only_replay.csv) and
[coverage totals](outputs/tables/arc_ball_only_coverage.csv).

## Demo visualizer

### Judge showcase and both models

Start the local server from the repository root, then open
`http://127.0.0.1:8770/`. The default source is the supplied Arc database.

```powershell
python arc-lbw-hackathon/judge_showcase.py
```

- **Generalised** uses the frozen seven-input Arc score and its original
  0.65 threshold. A call needs valid Arc marker, speed and position inputs.
- **Specialised** compares the legacy acceleration and six-sample, 10 ms
  first-rise intervals with supported DSCM movement intervals. The first
  surface remains unresolved unless the existing calibrated-geometry path
  supplies a verified order. The clipping gate is a historical diagnostic.

The supplied snapshot is historical development data. The judge view includes
all 68 deliveries for inspection. Its comparison uses the 37 scorable
archived labels and excludes disputed labels. The quick-select row groups
deliveries 46 and 53 as unresolved bat/pad examples, 35 and 71 as pad
examples, and 45 and 76 as bat examples. These groups guide the demo.
The side panel still shows the model call and available review evidence.
[Evidence and limits](REAL_MATCH_PLAN.md#parallel-evidence-and-decision-replay)

The specialised acceleration graph shows raw magnitude, near-rail samples and
first-rise intervals. Select a timeline rise to highlight it on the waveform
and move the virtual camera to that point in the flight. The pinhole panel
uses the selected delivery's measured Arc positions in a virtual camera.
On delivery 46, choose **Bowler’s end** to look down the pitch and zoom in
on the two candidate rises. The historical replay opens on this close-up.
Use **Play** to replay the current camera window. The numbered markers use
the nearest measured positions within 15 ms. The readout compares their
lateral `z` coordinates when each rise maps to a distinct sample. Drag the
virtual camera image to orbit around the trajectory. Scroll, pinch, or use
**Zoom** to enlarge the view. Use **Reset view** to restore the current
camera preset, or choose **Side-on** to return to the full flight.
Delivery 12 also has selectable iPhone 15 and iPhone 17 local fits, with
measured-versus-projected pixel positions and held-out error. The virtual view
and local phone fits provide no verified surface labels.

When a new batch arrives, restart with one of the following sources. Use
`--live` for a writer that appends complete newline-terminated deliveries.
The dashboard can start before that file exists. All three modes keep the
saved model frozen and omit the old review labels and delivery notes.
For the current working record shape, see
[Parallel contact evidence](#parallel-contact-evidence-and-held-out-evaluation)
and [Live model views](#live-model-views). A new SQLite file must use the
same Arc schema as the supplied snapshot.

```powershell
python arc-lbw-hackathon/judge_showcase.py --sqlite judges-arc.sqlite
python arc-lbw-hackathon/judge_showcase.py --input judges-arc.jsonl
python arc-lbw-hackathon/judge_showcase.py --live judges-live.jsonl
```

Use `--port` to change the local port. For a prediction export, pass
`--predictions` with a fresh JSONL path. Add `--model generalised` or
`--model specialised` to restrict the prediction JSONL to one model. An HTML
export with `--html` always compares both. For verified geometry, attach the
`collision_geometry.py` result to its JSONL delivery under
`collision_geometry` and supply `--capture-manifest` with the matching
delivery IDs, distinct camera references, measured synchronization bound and
calibration ID. Keep reviewer labels out of the model feed.

### Earlier demo and live view

Open `outputs/arc-contact-demo.html` in a browser for the self-contained,
video-free replay of the supplied deliveries. Use **Play** or select a delivery.
The view shows measured positions, generic bounce and contact markers, the
contact score, the abstention reason, and stump and LBW outputs. The tally counts
each visited delivery once. Delivery 40 is excluded.

To score each selected delivery through the Python model on demand, run the local
server and open `http://127.0.0.1:8765/`. The default server and the dashboard
check below use the local `lbw.sqlite` snapshot. Pass `--input path/to/arc.jsonl`
to use a normalized Arc export without the snapshot. JSONL inputs supply summary
fields, so the plot uses their markers when raw trajectories are unavailable.

```powershell
python arc-lbw-hackathon/demo_server.py
python arc-lbw-hackathon/demo_check.py
```

The second command checks every dashboard prediction and reason flag against the
frozen rehearsal. Regenerate the stand-alone replay with
`python arc-lbw-hackathon/demo_server.py --export arc-lbw-hackathon/outputs/arc-contact-demo.html`.

The **Threshold comparison** recomputes calls from saved development scores on the
original splits. The slider is exploratory and leaves the delivery replay and model
threshold unchanged. The **3D collision** view shows synthetic swept-sphere scenarios,
including an ambiguous overlap. The geometry is offline research evidence and is
outside the frozen model. The delivery 12 note records the real video timing finding.

### Live model views

Run `python arc-lbw-hackathon/demo_server.py --live arc-live.jsonl` and open
`http://127.0.0.1:8765/`. The writer should append one newline-terminated JSON
object per delivery with a unique `delivery_id`. The page can start before the
feed file exists. To rehearse the same views with recorded deliveries, use
`--live arc-lbw-hackathon/outputs/showcase_mock_live.jsonl --mock`.

- **Arc classifier.** Supply `speed_mph`, `bounce_t_ms`, `contact_t_ms`,
  `pitched_xz_m` and `contact_xyz_m` for the seven-input score and its
  contribution chart. The score is uncalibrated.
- **DSCM.** Supply `contact_trajectory_samples` from the contact marker's ball
  tag, covering up to 100 ms either side. Each sample has `t_ms` on the
  `contact_t_ms` clock, `xyz_m` and `is_valid_location`. When the contact
  sample list is absent or empty, the view uses `trajectory_samples` on
  the same clock. Velocity changes are compared with the bound derived from
  ±5 cm position error per axis. The view reports `UNKNOWN` contact order
  until separate geometry resolves it.
- **Optional DSCM geometry.** If independent camera validation resolves two
  contacts, supply `dscm_geometry_events` with one `BAT` and one `PAD` event.
  Each needs `contact`, `time_ms`, `time_error_ms`, `verified: true` and
  `shared_clock_verified: true`. Contact intervals must be separated. The view
  reports separately whether the sensor candidates corroborate the camera
  order. Omit this field for the current footage and for unverified live footage.

The pinhole view is a historical delivery 12 example. It lets you change phones
and inspect pixel residuals for fit frames, held-out approach frames and the
excluded contact sequence. This local fit did not establish metric calibration
and supplies no verified geometry events to either model.

## Sensor analysis

With the local snapshot in place, run the sensor prototype using the saved
annotations. Drop `--skip-video` when the source clips, FFmpeg and FFprobe are
available and you want to extract video evidence.

```powershell
python arc-lbw-hackathon/prototype.py --skip-video --delivery 38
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

### Offline clipping-aware replay

Use the separately supplied `lbw.sqlite` at the repository root to reproduce
the clipping experiment. The replay compares the current rolling median with
a median that excludes near-rail samples. It evaluates both merge windows and
writes per-delivery comparisons, quiet-flight counts, and the delivery 46
trace. For the footage review, use the matching clips under `lbw-videos/` and
check the pitch-bounce bracket before assigning an Arc peak to a visible strike.
See the [footage findings and bounce alignment](REAL_MATCH_PLAN.md#clipping-aware-detection-and-footage-review)
for the evidence and the decision to keep the demo settings.

```powershell
python arc-lbw-hackathon/benchmark_arc_clipping.py arc-lbw-hackathon/outputs/benchmarks/clipping
```

### Parallel contact evidence and held-out evaluation

To include acceleration evidence in `live_arc.py` output, supply
`acceleration_samples` for the contact marker's ball tag on the same clock.
Each item has `t_ms` and `axes` with three finite values in the raw Arc
accelerometer units. Supply the full trace so the rolling baseline and
thresholds match the replay. The trace must cover at least 50 ms on either
side of `contact_t_ms`. Include `bounce_t_ms` and, when available,
`turf_bounce_t_ms` as a list on that same clock.

`acceleration_review` shows both the legacy 25 ms candidates and the
clipping-aware 10 ms candidates. Timing uses the previous sample and the first
threshold crossing, including when the largest sample occurs later on a
clipped plateau. A missing previous sample in the same continuous segment
leaves the lower bound null. Candidate flags preserve pitch-bounce, later
turf-bounce and possible continuation explanations. Surface remains unresolved
from acceleration alone. If separately verified `dscm_geometry_events` are
available, supply `contact` (BAT or PAD), `time_ms`, `time_error_ms`,
`verified` and `shared_clock_verified`. Only a unique time-interval match
counts as a verified strike, and two verified strikes require disjoint
reference and rise intervals. The existing live first-contact decision and
LBW output still use the frozen settings.

Use the [capture and blind-review protocol](COLLISION_CAPTURE_PROTOCOL.md)
to create a manifest and reference files. Build one normalized Arc feed
with delivery IDs matching the manifest. Include the calibrated
`collision_geometry.py` result under `collision_geometry` where available.
Lock predictions before combining them with reviewer labels. Run these
commands from the repository root with fresh output paths:

```powershell
python arc-lbw-hackathon/contact_study.py predict study/manifest.json study/feed.jsonl study/predictions.json
python arc-lbw-hackathon/contact_study.py select study/manifest.json study/predictions.json study/dev-references.json study/selection.json
python arc-lbw-hackathon/contact_study.py score study/manifest.json study/predictions.json study/holdout-references.json study/holdout-report.json --selection study/selection.json
```

The report compares the frozen decision, acceleration candidates alone,
the frozen decision restricted to exactly one non-bounce candidate, and
geometry-assisted decisions on the same deliveries. It measures correct
calls, wrong calls, abstentions and unscorable deliveries per 100. Legacy
and clipping-aware timing are compared by unique matches to independently
timed contacts, including how often both strikes in a confirmed pair at
most 25 ms apart are recovered, and by unmatched rises and no-contact controls.
On fresh development sessions the evaluator also checks paired bat-first
and pad-first score thresholds. It selects the rule with the most correct
calls among those with a 95% Wilson upper bound at or below 10% wrong among
calls and 5% of all bat-first deliveries called pad-first. The held-out report
checks the same limits for the locked rule. Missing feed records count as
abstentions when a reference is available. Each first-contact class must
appear in at least two independent sessions in each split.

To reproduce the descriptive check with the supplied database and archived
delivery-level labels, substitute these commands:

```powershell
python arc-lbw-hackathon/contact_study.py historical study/replay
python arc-lbw-hackathon/contact_study.py predict study/replay/manifest.json study/replay/feed.jsonl study/replay/predictions.json
python arc-lbw-hackathon/contact_study.py score study/replay/manifest.json study/replay/predictions.json study/replay/archived_reviewer_labels.json study/replay/report.json --historical-descriptive
```

## Video verification

After generating the sensor candidates, run the video verification checkpoint from
the repository root:

```powershell
python arc-lbw-hackathon/video_validation.py --delivery 38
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

Run `python arc-lbw-hackathon/stereo_reconstruction.py input.json output.json`
when calibrated footage is available. Supply `delivery`, `coordinate_frame`,
two `projection_matrices` in a shared metric frame, and held-out
`held_out_reference_points` with `name`, `xyz_m` and a two-camera `pixels` pair.
Provide `max_reference_error_m`, `max_reprojection_px`, `max_frame_skew_ms`
and `min_ray_angle_deg` from the calibration and timing evidence. Each
`frame_pairs` entry provides `frame_indices`, `aligned_times_ms`,
`alignment_uncertainty_ms` and undistorted two-camera pixel pairs under
`landmarks` for any visible `ball`, `bat_top`, `bat_bottom`, `pad_top`
and `pad_bottom`. Missing landmarks are reported explicitly. Outputs provide
3D points and their quality checks for offline review before a collision sweep.

To propagate measurement uncertainty, add an `uncertainty_bounds` object with
bounded per-coordinate `pixel_error_bound_px`, held-out-supported
`camera_error_bound_m`, and `max_landmark_speed_m_s`. Accepted landmarks then
include `xyz_error_bound_m` from pixel sensitivity, camera error and frame skew
times speed. Pixel sensitivity uses a first-order linearization, which must be
checked against held-out metric controls before using the result as a conservative
bound.

Fit intrinsics and the paired camera pose from synchronized calibration-board
views with `calibrate_stereo.py`. Its output is in camera 1's metric frame and is
only a fit; add separate surveyed, non-coplanar held-out controls before using the
matrices in reconstruction:

Input JSON contains `image_size_px: [width, height]` and at least six `captures`.
Each capture has corresponding `object_points_m`, `camera1_pixels` and
`camera2_pixels` arrays in the same point order. Board coordinates are local metric
coordinates for that board pose.

```powershell
python arc-lbw-hackathon/calibrate_stereo.py paired-board-views.json stereo-calibration.json
python arc-lbw-hackathon/calibrate_stereo_check.py
```

For geometry-based collision ordering, prepare timestamped ball-centre keyframes
and closed BAT/PAD triangle meshes at the same timestamps and in one metric frame.
Include a position error bound per ball point and mesh pose, an alignment-time error
bound, a pose source and the four evidence-quality flags. Follow
[the capture protocol](COLLISION_CAPTURE_PROTOCOL.md), then run:

```powershell
python arc-lbw-hackathon/register_mesh_poses.py stereo-and-template-input.json collision-input.json
python arc-lbw-hackathon/collision_geometry.py path/to/collision-input.json path/to/collision-result.json
python arc-lbw-hackathon/collision_geometry_check.py
python arc-lbw-hackathon/stereo_reconstruction_check.py
python arc-lbw-hackathon/register_mesh_poses_check.py
python arc-lbw-hackathon/stereo_collision_pipeline_check.py
python arc-lbw-hackathon/calibrate_stereo_check.py
python arc-lbw-hackathon/track_image_points_check.py
```

`register_mesh_poses.py` accepts stereo-reconstructed 3D points paired with named
landmarks on local measured object models, fits a rigid pose per synchronized frame,
and emits the meshes for the sweep. It consumes reviewed image tracks and preserves
their provenance and per-frame error bounds.
The end-to-end synthetic check exercises pixels through contact ordering.

For seeded per-camera tracking, provide a reference frame, a range of frame indices,
and named seed pixels for the ball and object landmarks, then run:

```powershell
python arc-lbw-hackathon/track_image_points.py tracking-seeds.json tracked-pixels.json
python arc-lbw-hackathon/track_image_points_check.py
```

The tracking JSON has `video`, `camera`, `reference_frame_index`,
`first_frame_index`, `last_frame_index`, and a `landmarks` map such as
`{"ball_center": [u, v], "blade_tip": [u, v], "pad_top": [u, v]}`. Seed each
camera separately.

This uses pyramidal Lucas–Kanade flow with forward/backward and patch-error gates;
it stops following a landmark after it is lost and requires manual review. Its
forward/backward residual is a tracking diagnostic, not a calibrated pixel-error
bound. Pair the two camera tracks only after frame synchronization is verified.

The solver compares earliest possible contact intervals with guaranteed-by times.
It feeds the existing live adapter through its optional `collision_geometry` field;
unverified geometry stays `UNCERTAIN`. The supplied videos do not yet have a passing
metric calibration and synchronization package, so they cannot produce a real
measured collision call. Keep the reviewer labels separate from visual ground truth
with this inventory:

```powershell
python arc-lbw-hackathon/contact_reference_inventory.py arc-lbw-hackathon/outputs/tables/contact_reference_inventory.csv
```

Check the saved grouped fold predictions against a requested maximum wrong-call
rate. This reports viable threshold candidates but does not fit or select a
production threshold:

```powershell
python arc-lbw-hackathon/risk_coverage_report.py arc-lbw-hackathon/outputs/tables/risk_coverage_10pct.csv --max-error-rate 0.10
```

Run `python arc-lbw-hackathon/stereo_dataset_check.py` to screen all supplied
deliveries for usable phone views, shared marker windows and possible static
calibration matches. The CSV records readiness per delivery. Feature matches
remain provisional until they are geometrically verified, and the screening
does not estimate metric camera poses or assign collision labels.

Run `python arc-lbw-hackathon/video_review_queue.py` to rebuild
`outputs/tables/video_review_queue.csv` after updating the landmark or annotation tables.
Start with the visually verified contact that still needs a clock landmark, then the
deliveries with a pitch bounce already bracketed in both views. The screening rows identify
clips where the estimated bounce and contact fall inside both phone files. Those rows
still need visual review. The width of a visible bounce bracket measures frame-review
resolution. Clock uncertainty has its own column and stays blank when unmeasured.
