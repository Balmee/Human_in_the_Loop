# Final report

> **Status update — 10 December 2026.** This report's sensor analysis is based on the supplied 68-delivery SQLite test set. Later work is recorded in [the real-match plan](REAL_MATCH_PLAN.md), which is the current reference for the submission model, reviewer labels and collision pipeline.

The prototype runs on all 68 deliveries and emits 663 candidate windows. It records
`UNCERTAIN` for contact order on every delivery and `INCONCLUSIVE` for the combined result
with the supplied data. A later reviewer import provides development class labels for 37
deliveries (24 pad-first and 13 bat-first); delivery 40 was excluded, and delivery 66 lacks
bounce fields needed by the full model. These labels do not provide verified contact times
aligned to the sensor clock, so they do not resolve the event-level timing limitation
described below. The supplied SQLite input also has no Arc stump predictions. See
[the data audit](outputs/report.md) for sensor coverage, clipping, metadata, video findings
and dataset discrepancies.

The fitted ball-only model is experimental and uncalibrated. Its whole-session check cannot
score bat-first examples, and its mixed-session diagnostic shows substantial errors and
abstentions. The current adapter preserves stump projection separately and abstains when
contact evidence is uncertain; the development checks do not support a reliable contact-order
claim. The latest stereo and moving-mesh collision tools have synthetic checks, but no real
collision result is available because metric camera calibration, contact-frame
synchronization and registered bat/pad poses are still missing. Follow the real-match plan
for intake and evaluation checkpoints; keep the 11 December feed held out from fitting.

## Impact evidence

The detector runs per delivery and tag. Exact timestamp ties retain the sample with
largest acceleration norm and lowest index on a tie. It splits at gaps over 15 ms and
subtracts a centered 100 ms rolling median from the magnitude. The threshold is the larger
of 0.15 recorded units and six scaled MADs within the segment. Positive exceedances are
grouped within 25 ms and padded by up to 20 ms without crossing a segment boundary. It
uses measured time for jerk and the impulse proxy and omits intervals below 1 ms from
jerk. There is no frequency-domain filtering or spectral attribution. Grouped duration
sums elapsed intervals between consecutive above-threshold samples.

270 windows contain a near-rail sample. The delivery impact baseline emits
`IMPACT_DETECTED` for 64 deliveries with at least one window of five or more samples
without rail values, and `IMPACT_UNCERTAIN` for the remaining four. A candidate may
represent release motion, a bounce, a net strike or an unidentified disturbance. The
10 plotted windows were reviewed as signal examples. To avoid implying contact ground
truth, their plot titles use the nearest tracker marker as context.

## Trajectory evidence

Using valid positions in the same contiguous segment, fit separate least-squares 3D
lines before and after the candidate using 45 ms and 75 ms spans, an 8 ms exclusion
on either side, and at least four points on each side. Slopes use seconds and are
reported in m/s. Export fit residuals, fitted speeds, velocity change, angle and
post-event deviation from the pre-event extrapolation. The screen requires median
deviation to exceed both 10 cm (twice the stated 5 cm bound) and twice the sum of the
fit RMS residuals for both spans. It also requires change vectors to agree in direction
(cosine at least 0.7) and magnitude (within a factor of two). This is a heuristic
sensitivity screen. There is no calibrated uncertainty distribution or significance test.

94 windows pass the screen, and 569 are unstable or insufficient. The variance field
was audited but its relationship to position noise has not been established, so it
does not weight the fits. Clipping, sample gaps and other events in the fit span can
compromise interpretation. In delivery 38, event 1 is 7.85 ms after the tracked contact
marker and meets the motion-change screen. Its acceleration is clipped and the fit angle
is conditional on the window. The coach note is unverified, so the demo abstains.

## Evidence and Arc integration

[Event features](outputs/tables/event_features.csv) join data by delivery, tag and event
time and link each candidate to the source sample index and window bounds.
[Trajectory features](outputs/tables/trajectory_features.csv) preserve both fitted
window choices where available. [Decisions](outputs/tables/decisions.csv) keep impact
evidence, contact order and Arc's projected stump result in separate fields. When Arc
output is supplied, the prototype preserves its reported confidence for inspection.
Live quality policy and a confidence threshold for an actual Arc predictor depend on
the production contract and calibration. This prototype is a simplified decision aid
with no automated umpiring claim.

## Video verification

The [video audit](outputs/tables/video_audit.csv) documents 192 clips at approximately
60 fps. File bounds support approximate phone-frame review for 638 of 663 sensor
windows, with the clock offset still unverified. Delivery 38's candidate is visible
near the front leg in both phone angles, but the overlapping bat and pad make order
ambiguous. The [comparison table](outputs/tables/sensor_video_comparison.csv) records
candidate times, approximate frame indices, review sheets and label provenance.
The follow-up native-frame review produced one visually verified pad-only delivery.
The sensor abstained on that delivery. No contact labels could be aligned to a
verified sensor-clock contact time. See
[the timing and contact review](outputs/report.md#native-frame-timing-and-contact-review).

## Next experiment

Record a shared visible and sensor-detectable sync landmark, capture native high-frame-rate
views of the contact zone, and have two independent reviewers annotate clear single and
ordered double contacts, including uncertainty. Log ball/device-to-tag mapping,
accelerometer full scale, gravity handling, and tracking quality calibration. Repeat
each contact class across tags, speed bands and sessions. Increase accelerometer range
and sampling rate if the captured impacts still clip or merge. Obtain Arc stump results
for the same delivery IDs and reserve entire sessions for evaluation.
