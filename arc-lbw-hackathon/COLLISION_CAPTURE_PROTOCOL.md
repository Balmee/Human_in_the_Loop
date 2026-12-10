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
