# Capture protocol for contact-order geometry

The collision pipeline needs synchronized ball, bat and pad geometry in one metric
frame. The supplied phone clips do not meet that requirement: their camera poses,
contact-frame synchronization and moving-object registration are unverified. Do not
set the evidence-quality gates to `true` for those clips.

## Cameras and synchronization

- Use two fixed, overlapping views of the full contact volume. Choose viewpoints
  with useful triangulation angle and no bat/pad occlusion at the likely impact zone.
- Prefer hardware-triggered global-shutter cameras with exposure timestamps on one
  clock. Use a shared LED/timecode visible in both views at the start and end of each
  session to measure any drift independently.
- Set frame rate from the smallest first-contact separation the reference labels
  must resolve. Aim for at least five frames across that separation; for a 5 ms
  separation, use at least 1,000 fps. Keep exposure short enough to avoid motion blur.
- Record clock offset, drift, frame timestamp semantics, dropped-frame counts and
  a measured synchronization error bound. Audio sync alone is not adequate for
  millisecond contact ordering.
- Map both sets of video presentation timestamps to Arc `contact_t_ms` units.
  Record the mapping and its residuals using shared observable timing events
  before and after each block. If an Arc-visible pitch bounce supplies an anchor,
  verify the mapping against a separate landmark and include exposure timing,
  residual drift and Arc sample spacing in the bound. Keep the blade, pad and
  ball visible through the full contact window.

## Metric calibration

- Lock focus, zoom, stabilization and camera position. Calibrate each lens and
  distortion at the recording resolution.
- Survey non-coplanar control points across the ball flight and contact volume,
  including points in front of and behind the wicket plane. Hold out separate
  controls near the contact zone for metric and reprojection checks.
- Save camera matrices, distortion parameters, calibration images, control-point
  coordinates, residuals and a metric camera-error bound. A good fit to coplanar
  stump points alone does not establish depth scale.
- `calibrate_stereo.py` can fit both camera models from six or more paired board
  poses with corresponding board-local metric points and pixels. It reports fit
  residuals and returns projections in camera 1's metric frame. This fit is not
  the held-out validation: check the output against separate surveyed, non-coplanar
  controls around contact before allowing collision calls.

## Object geometry and trajectories

- Measure ball radius and digitize the bat and pad collision surfaces. Preserve the
  real blade thickness and face, pad outline and relevant seams/edges. Avoid replacing
  a broad blade with a single centreline capsule.
- Track the ball centre and enough visible bat/pad landmarks to register their
  surfaces in the calibrated frame for every exposure around first contact. Record
  per-frame localization or pose error bounds and the source of each annotation.
- Fit the incoming ball trajectory using pre-contact observations only. Keep
  post-contact frames out of the prediction fit. Preserve raw pixels, frame times,
  3D points, meshes, error bounds and overlays for independent review.

## Reference labels

- Two reviewers independently label `BAT_FIRST`, `PAD_FIRST`, `SIMULTANEOUS`,
  `NO_CONTACT`, `AMBIGUOUS` or `UNAVAILABLE`, and mark first/second contact frame
  intervals. Adjudicate disagreements without viewing model predictions.
- Include both first-contact classes across multiple sessions, speeds, tags and
  camera setups, plus ambiguous and no-contact controls. Keep entire sessions out of
  threshold selection and fitting for final evaluation.
- Freeze delivery IDs, label provenance, timing brackets, inclusion criteria and
  splits before scoring. Keep umpire outcomes separate from contact-order labels.

## Next capture block

Reserve two fresh development sessions and at least two separate, untouched
holdout sessions. Capture the following targets in mixed order within each
session. Vary speed, separation and tag across sessions where practical.

Use the [four-session operator shot plan](capture_operator_plan.csv) to run
each session in the listed attempt order. It contains 84 attempts per session.
Keep the CSV with the recording crew so the reviewers see only the blind packet.

For `planned-development-01`, use the
[recording-day checklist](CAPTURE_DEV01_CHECKLIST.md) and copy the
[ready-to-fill manifest](capture_dev01_manifest.template.json). Its 84 rows
follow the same attempt order and leave delivery and evidence fields blank.

| Intended action | Attempts per session | Evidence to capture |
| --- | ---: | --- |
| Bat only | 30 | Single contact, with pad close to the path on some deliveries |
| Bat then pad | 20 | Pairs below 10 ms, around 10–25 ms and above 25 ms |
| Pad only | 12 | Single contact, including blade near misses |
| Pad then bat | 12 | Both close and visibly separated pairs |
| Near miss | 10 | No batter contact, with pitch and later turf bounces when visible |

These are operator targets. Save what actually happened, including failed and
ambiguous attempts. Keep the target sequence out of the reviewer packet. At
zero observed errors, the evaluator's 95% Wilson upper bounds require at least
35 assessable calls for the 10% limit and 73 reviewed bat-first deliveries for
the 5% limit. Allow for unscorable footage and repeat sessions if needed.
Report the individual sessions alongside pooled rates because deliveries in
the same session can share conditions and sources of error.

## Blind review workflow

Create a JSON manifest with one object per delivery. For example:

```json
[
  {
    "delivery_id": "new-delivery-001",
    "session_id": "capture-dev-01",
    "split": "development",
    "camera_a": "capture-dev-01/001-a.mp4",
    "camera_b": "capture-dev-01/001-b.mp4",
    "sync_error_ms": 0.4,
    "calibration_id": "calibration-dev-01"
  }
]
```

The sync value above illustrates the format. Enter the measured bound or
`null` when no shared-clock bound is available. Keep the clock mapping,
calibration and held-out control results with the capture. Keep clips labelled
with IDs that do not reveal the intended contact. A session belongs to exactly
one split and delivery IDs must be unique.

Run from the repository root. Create a working folder first. Run the packet
command with each split name to generate its blank review CSV.

```powershell
python arc-lbw-hackathon/contact_capture.py packet study/manifest.json study/dev-blind.csv --clips-root study/clips --split development
python arc-lbw-hackathon/contact_capture.py adjudicate study/manifest.json study/dev-review-a.csv study/dev-review-b.csv study/dev-references.json --split development
```

Give each reviewer a separate copy of the blank CSV and the same two clips
and clock mapping. Reviewers fill in distinct `reviewer_id` values, a
`label`, and the earliest and latest `first_lo_ms` and `first_hi_ms` times
consistent with the frames. For a confirmed second strike fill
`second_surface` (`BAT` or `PAD`) and the second lower and upper times.
Use `second_unresolved=yes` if there is a resolved first strike and the
footage leaves a possible second strike uncertain. A simultaneous label
also requires an interval; obscured or otherwise unresolvable first surface
is `AMBIGUOUS`. Keep release, pitch and later turf bounces out of the
batter-contact labels. Take notes on frame indices, occlusion and any
disagreement without opening model or geometry predictions.

Adjudication combines overlapping reviewer intervals with the measured sync
bound. Distinct first and second intervals must remain separated after that
expansion. Surface and timing disagreements remain visible as ambiguous or
unresolved. The geometry operator works independently from the label
reviewers using calibrated tracking and the pipeline below. Keep holdout
labels sealed until the rule is selected from development sessions.

## Geometry input and output

`collision_geometry.py` accepts timestamped ball-centre keyframes and timestamped
triangle meshes for BAT and PAD, all in the same metric frame. Mesh topology must
remain fixed between keyframes; vertex motion is linearly interpolated. Each ball
point and mesh pose carries a conservative positional error bound. The delivery also
supplies an alignment-time error bound, pose source and four explicit evidence gates.
The solver compares the earliest possible interval with the other object's
guaranteed-by time. Overlapping intervals, missing geometry, or a failed evidence
gate produce `UNCERTAIN`.

The stereo tool can attach a first-order pixel-localization bound, a caller-supplied
camera-model bound and a motion-times-sync bound to reconstructed landmarks. Its
pixel propagation is a local linearization; validate those bounds against held-out
metric targets before using them as conservative geometry inputs.
