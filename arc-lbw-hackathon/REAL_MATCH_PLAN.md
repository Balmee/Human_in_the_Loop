# Real-match LBW checkpoints

The supplied `lbw.sqlite` and its footage are test material. The 11 December Arc
delivery is a second, unseen test at submission. The supplied test set has already
been inspected to check data quality, timing and the live interface. It has three
visually verified pad-only references, zero verified bat-first references, and one
local interval comparison. The baseline abstained on all three references.
Keep both sets out of fitting and threshold selection. Use an independently labelled
training set for those steps. None is currently available in the working data.

The real-match demo must show first relevant contact, Arc's stump projection and
the resulting LBW interpretation for the same delivery. A full LBW determination
also requires the applicable match-rule inputs and an independently verified outcome.
If Arc supplies only contact evidence and stump projection, the demo can report
an LBW candidate with the outstanding conditions shown. Contact-order and
end-to-end LBW performance require separate reference labels and denominators.

| Checkpoint | Status | Completion evidence |
|---|---|---|
| 1. Preserve and inventory | Intake tooling ready. Arc files pending. | Preserve source paths and bytes, record SHA-256 and metadata, inspect schemas, and document stable delivery IDs and joins across files. Store the manifest and data dictionary outside raw data. |
| 2. Verify labels and timing | Existing review workflow ready. Match verification pending. | Record two-angle visibility, reviewer agreement and provenance, drift and alignment brackets, and inclusion reasons. Keep human reference labels separate from machine and operator outputs. |
| 3. Reconstruct the 3D ball state | Existing fit is exploratory. Match calibration pending. | Confirm units, clock, tag placement and frame. Fit multiple valid pre-contact points only. Record position, velocity, fit residuals and uncertainty alongside the prediction timestamp. |
| 4. Register collision geometry | Pending calibrated geometry. | Establish radius, moving bat and pad poses, their registration to the ball frame, pose coverage and uncertainty. Inspect overlays and known reference points. |
| 5. Predict earliest collision | Moving triangle-mesh sweep implemented; synthetic checks pass. Real calibrated camera poses, synchronization and mesh registration are unavailable. | Supply timestamped ball centres and closed BAT/PAD meshes in one metric frame with spatial and clock-error bounds. Compare earliest possible contact with the other object's guaranteed-by time. |
| 6. Evaluate on real deliveries | Pending eligible held-out deliveries. | Freeze code, thresholds, calibration rules and eligibility before unblinding outcomes. Compare sensor-only, collision-only and combined outputs on the same deliveries. Report verified class counts, coverage, abstentions and per-class results where supported. |
| 7. Integrate and demonstrate | Existing stump adapter smoke-tested with synthetic inputs. | Join real Arc stump outputs by stable delivery ID. Show contact evidence, geometry, projection, rule eligibility and final interpretation. Report any missing evidence and review failures. |

## 3D baseline design

Use the finite-radius ball against timestamped, closed triangle meshes for the bat
and pad. Interpolate calibrated vertices between adjacent frames. Compare each
object's earliest possible contact interval with the other object's guaranteed-by
time after adding localization, pose and timing error bounds. A swept collision and
an accelerometer burst are separate evidence. Both remain separate from the verified
video label and Arc stump prediction.

Test the effects of uncertainty in ball position, velocity, object poses and clocks.
Confirm the match-data position error with Arc before choosing a bound. If feasible
bat and pad contact intervals overlap, or if a plausible earlier contact cannot be
ruled out, return `UNCERTAIN`. Use `NO_COLLISION_IN_HORIZON` only when available
geometry and time coverage support that result. Avoid using post-contact video
or sensor observations to choose the prediction start or estimate pre-contact state.
If video supplies model poses, preserve an independent review of the actual contact.

## Run order for 11 December

1. Inventory the delivered files and map delivery IDs. Confirm sensor placement,
   units, coordinate frame, timebase, calibration, pose sources and Arc stump fields.
2. Establish eligibility and reference-label provenance. Keep the final match or
   session grouped and untouched for tuning. If only a single match is supplied,
   use it as a single held-out test against development work done elsewhere.
3. Freeze the scoring protocol and predictions before opening final reference labels
   to the tuning workflow. Run all available baselines using identical evaluation IDs.
4. Show counts and failure cases. If timing, 3D pose registration, or the verified
   class balance is insufficient, show the reproducible pipeline and quantify what
   could be evaluated. A successful synthetic collision test is engineering evidence.

Checkpoints conclude with the changes, verification, open issues and proposed
next sequence. Pause for review before starting that sequence.

## Live operation without video

Use the supplied test footage offline to establish reference labels and audit the
observed ball metrics. Live input consists of Arc's
ball speed, bounce and generic contact markers, contact coordinates, and stump
projection where supplied. Raw ball samples and their timing are useful if Arc
supplies them. Analysis over a post-contact window adds latency and depends on
those samples being available. No camera is required by the live adapter.

The three reviewed test deliveries are pad-only. Delivery 4 has a clipped
candidate near the tracked contact with insufficient trajectory fits. Delivery 12
has a clipped candidate compatible with the video timing bracket and a large fitted
direction change whose trajectory screen did not pass. Delivery 40 has no detected
candidate within 50 ms of the tracked contact marker. The marker tolerance is for
triage. Only delivery 12 has the independent interval check. These examples
establish that a pad strike can produce a strong peak or evade this detector.
They provide no labelled bat-first comparison or basis for a hard speed, peak,
bounce-to-contact or contact-position threshold.

The standalone swept-sphere primitive tests linear relative motion against moving
spherical proxies. Its synthetic tests cover bat-first, pad-first, near misses,
missing geometry and overlapping bounds. Real bat and pad poses have not been
registered to Arc's coordinate frame from the supplied footage. Ball coordinates
alone do not supply those poses. Consequently geometry does not cast a live vote
under the current feed. The live adapter abstains on contact order and preserves
the independent stump projection and reason flags.

If match-day video is unavailable, retain live outputs for later adjudication.
A separately sourced contact-order reference could still support evaluation.
Without one, report operational coverage, latency when measured, and abstentions.
An umpire's overall decision alone does not establish which surface the ball hit first.

The supplied SQLite test export has now been mapped and replayed without video
for all 68 deliveries. The normalized input reproduces the same delivery decisions
through the live JSONL interface. It gives an export-to-adapter mapping for the
known schema. The new match feed schema and its stump-prediction fields still need
verification at intake.

### Reviewer labels for the supplied test set

The later reviewer file covers 38 of the 68 deliveries. It identifies 24 pad-first
and 14 bat-first deliveries, including seven explicit bat-then-pad sequences.
Thirty deliveries were omitted. The import joins on Arc's delivery ID and keeps
the original reviewer terms. The file provides contact order without timestamps,
so it supports delivery-level comparison. It supplies no sensor-clock validation
of individual impact windows.

Delivery 40 has a reviewer disagreement. The supplied review says bat-first and
the earlier visual review recorded pad-only. Keep that case flagged for adjudication
before including it in a consensus reference set. The current sensor baseline
abstains on all 38 reviewed deliveries. The labels are held with the supplied
test set under its designated role.
[Imported contact labels](outputs/tables/reviewer_contact_labels.csv)

## Submission preflight

Run `python arc-lbw-hackathon/submission_check.py` from the repository root. It
checks the process-level JSONL contract, optional fields, timing flags, projection
booleans, abstention and synthetic collision cases. It uses no test deliveries or
footage. A passing preflight verifies the submission interface and geometry code
under synthetic inputs. The submitted model has no fitted ball-only bat/pad
classifier. The live baseline currently abstains on every contact-order decision.

### Fitted ball-only baseline for the 11 December submission

The user subsequently authorised training with the confirmed labels from the
supplied export. Those deliveries are now development data. The 11 December
feed remains the unseen test. Delivery 40 was excluded from fitting and every
development check. The 37 other confirmed labels comprise 24 pad-first and
13 bat-first deliveries. Delivery 66 has no bounce fields, leaving 36 complete
deliveries for the final fit.

The initial model uses standardised speed, bounce-to-contact duration, pitch x/z
and tracked contact x/y/z. It uses class-balanced logistic regression with C=1 and
a fixed 0.65 score threshold in either direction. The score is uncalibrated. Session,
notes, video and stump outcomes are absent from the feature inputs. The recorded
stump projection remains a separate decision input.

All bat-first examples occur in one recording session. Holding it out leaves a
single-class training set, so whole-session validation cannot establish bat-first
performance. In the two pad-only session folds the model gave three correct pad
calls, five bat calls and seven abstentions. In a separate within-session diagnostic
using three ordered blocks on the mixed session, the model issued 13 calls on 22
deliveries: seven correct bat calls, four incorrect bat calls on pad labels, and
two incorrect pad calls on bat labels. Nine were uncertain. This is an exploratory
diagnostic on inspected development data and shows substantial confusion.

Run the live adapter with the exported model explicitly enabled. Preserve frozen
predictions and report test coverage and errors once independent tomorrow labels
are available. The model is experimental and the current checks give no basis for
a reliable match-day contact-order claim.

### Contact-window feature comparison

The augmented experiment uses the closest detected acceleration candidate within
50 ms of Arc's generic contact marker. It adds peak acceleration, the change in
fitted speed and direction, and flags for clipping and trajectory support. Missing
numeric fields use training-fold medians and missingness indicators. Candidate
selection uses no contact labels or video timestamps. The comparison reuses the
summary model's splits, regularisation, class weights and abstention threshold.
It uses post-contact samples and therefore assumes the feed supplies those samples
with enough time to calculate the fits.

| Development check | Model | Correct | Incorrect | Abstained | Unscorable fold |
|---|---|---:|---:|---:|---:|
| Held-out sessions | Summary | 3 | 5 | 7 | 22 |
| Held-out sessions | Augmented | 6 | 7 | 2 | 22 |
| Ordered blocks in mixed session | Summary | 7 | 6 | 9 | 0 |
| Ordered blocks in mixed session | Augmented | 8 | 9 | 5 | 0 |

Peak acceleration was available for 24 of 37 labelled deliveries. Twenty selected
windows were clipped. Speed and direction changes were available for 18 deliveries,
and 12 selected windows passed the trajectory support screen. The augmented model
called more deliveries but also made more errors in both checks. In the mixed
session it increased bat-first calls incorrectly reported as pad-first from two
to three and reduced accuracy among calls from 7/13 to 8/17. The held-out
session with all the bat-first cases remains unscorable. The summary model remains
the submission baseline. Delivery 40 was excluded, and the 11 December test data
was unused.
[Paired predictions](outputs/tables/arc_contact_feature_comparison.csv)

### Position-only, quality-screened trajectory comparison

This experiment reads position samples from the same tag around Arc's tracked
contact marker. It uses no acceleration or acceleration-derived event selection.
It retains the existing 45 and 75 ms trajectory fits, 8 ms contact guard, 15 ms
gap limit, minimum sample coverage and 5 cm heuristic screen. The screen checks
both fit windows for meaningful and consistent changes. Seventeen of 37 deliveries
passed it, and 16 also supplied the summary model's inputs.

Both the summary and augmented classifiers were also fitted and evaluated on
identical trajectory-eligible subsets of the original folds. In the within-session
ordered blocks, the matched summary and original models each produced five correct,
three incorrect and three uncertain results on the 11 eligible deliveries. Adding
speed and direction changes produced four correct, four incorrect and three
uncertain results. The additional error was a bat-first delivery called pad-first.
In the held-out-session diagnostic only five trajectory-eligible pad-first deliveries
were scorable. The current model made three wrong calls and abstained twice. The
matched summary made four wrong calls and abstained once. The trajectory model
made five wrong calls. No held-out bat-first fold was trainable.

The added features did not improve either diagnostic. The submitted summary
model remains unchanged. Delivery 40 and the unseen match data were excluded.
[Trajectory fit quality](outputs/tables/arc_contact_marker_trajectory_fits.csv)
· [Paired comparison](outputs/tables/arc_trajectory_only_comparison.csv)

### Order of work to reduce abstentions

1. Improve labels and timing with offline stereo reconstruction. Start with
   delivery 12 as a clear pad reference, then check disputed or obscured examples
   where calibration and visibility support a useful result. Build varied verified
   examples of both classes across sessions.
2. Fit and evaluate a reduced-input fallback on independently labelled deliveries
   with missing summary fields. Keep its predictions and coverage distinct.
3. Set call thresholds on held-out development sessions to increase coverage while
   tracking incorrect pad-first calls on bat-first deliveries.

The stereo reconstruction tool is implemented and checked on synthetic calibrated
views. For delivery 12 the local bounce timing bracket and visible pad label still
stand. The supplied phones have no verified metric stereo calibration and the
existing cross-view feature check did not recover it. No real 3D collision result
or new training label was generated. Camera calibration and synchronised pixel
correspondences are required to continue the real-data reconstruction. The
current Arc submission model stays frozen.

### Reduced-input fallback check

An offline fallback used speed and tracked contact x/y/z, with the original
development folds, regularisation, class weights and 0.65 call threshold. It
was only eligible to replace an abstention caused by missing full-model inputs.
The one labelled example of that route, delivery 66, still abstained in the
ordered-block check with a bat-first score of 0.486. Its whole-session fold
could not be fitted because training then contained only pad-first examples.
The fallback changed zero baseline outputs. In the previous rehearsal, seven of
11 input failures had enough fields to reach this fallback, which is input
eligibility alone.

As a standalone model, reduced inputs produced 7 correct, 5 wrong and 10
abstentions in the 22-delivery ordered-block check. The summary baseline had
7 correct, 6 wrong and 9 abstentions. In the 15 scorable pad-only held-out
deliveries, reduced inputs produced 4 correct, 6 wrong and 5 abstentions,
versus 3 correct, 5 wrong and 7 abstentions for the baseline. The 22-delivery
held-out mixed-session fold remains unscorable. The fallback was not enabled
for submission. Delivery 40 was excluded and the unseen test was unused.
[Reduced-input results](outputs/tables/arc_reduced_input_summary.csv)

## Geometry-first implementation and evidence status

The new offline path reconstructs points from calibrated stereo projections,
registers measured local BAT/PAD meshes to named 3D landmark tracks with rigid
least-squares poses, then sweeps the finite-radius ball against the moving meshes.
It reports earliest possible intervals and guaranteed-by times with summed spatial
and alignment-time bounds. The live adapter accepts this result and only uses a
geometry class when its calibration, synchronization, registration and pre-contact
fit gates pass.

Synthetic checks cover moving-mesh contact, order swaps, near misses, overlap,
large timing error, pose registration, stereo error propagation and the full
pixel-to-collision handoff. These checks establish engineering behavior only.
They do not validate camera tracking or collision order in the supplied footage.
The new seeded optical-flow utility tracks manually selected ball, blade and pad
image points in each camera with forward/backward quality checks; it stops on a
lost point and marks every pixel error estimate as uncalibrated. No tracks were
generated from the existing videos because seed locations, calibration and
verified frame pairing are absent.
The current data inventory has 24 reviewer pad-first and 14 reviewer bat-first
labels, but only one session contains both classes; one bat-first label conflicts
with the video review. There are two resolved delivery-level video references and
one disputed reference, zero timed video references, and zero measured 3D collision
results. See [reference inventory](outputs/tables/contact_reference_inventory.csv).

An illustrative 10% selective-error target with a 95% Wilson upper bound has no
eligible threshold in the saved grouped predictions. The within-session split is
not session-independent, and held-out-session scores cover only pad-first cases.
No production threshold or probability calibration is supported. See
[risk/coverage report](outputs/tables/risk_coverage_10pct.csv). New synchronized
captures, reviewed pixel tracks and independently labelled sessions remain needed
to produce a measured real-delivery prediction.

### Depth-two tree and video pad baseline

The depth-two tree made 9 correct calls, 12 errors and 1 abstention in the mixed-session check. The full logistic model had 7 correct, 6 errors and 9 abstentions, and the reduced logistic model had 7 correct, 5 errors and 10 abstentions. Retain these [paired predictions](outputs/tables/arc_tree_comparison.csv) for the next model review.

The [side-on crops](outputs/figures/pad_reference_views.jpg) show colour and motion candidates relative to manually outlined pads on deliveries 4, 12 and 40. Candidate overlap is visible in all three selected positive brackets. Its false-positive rate is unknown. Delivery 40 has conflicting first-contact labels. The offline [Arc pad baseline](pad_reference_experiment.py) uses only Arc features for inference and defaults to bat below the pad threshold or with missing required inputs. Holding all three references out of fitting gave bat defaults for 4 and 12 and a pad call for 40. No reference passed the trajectory quality screen. The grouped mixed-session check detected 1 of 9 reviewer pad-first deliveries and called 4 of 13 bat-first deliveries pad-first. Keep default calls identifiable in the [evaluation data](outputs/tables/pad_default_bat_checks.csv).

## Model decision for the current Arc feed

Use the saved seven-input logistic model at its **0.65 score threshold** as the
experimental contact-order baseline for the demo and paired evaluation. Keep
the 45 ms and 75 ms split trajectory fits and the existing 25 ms acceleration
merge window. Use DSCM to surface candidate movement changes for review. Its
contact-order output remains `UNKNOWN` until separate, verified geometry
resolves it. Keep the stump projection as a separate input to the LBW review.

| Decision | Evidence from the supplied 68-delivery export |
|---|---|
| Keep the frozen contact score and its abstention band. | The 0.65 threshold gave 7 correct calls, 6 wrong calls and 9 abstentions in the 22-delivery mixed-session diagnostic. At 0.58 it gave 10 correct calls, 8 wrong calls and 4 abstentions, including one additional bat-first delivery called pad-first. All 13 usable bat-first labels came from one session. Holding that session out leaves a single-class training set, so the available labels provide no independent bat-first performance estimate or basis for switching to XGBoost. [Saved threshold comparison](outputs/five_settings_heldout_summary.json) |
| Keep the split line fits. | Across 221 forecasts on 42 deliveries, the 75 ms line fit had 22.96 cm 3D RMSE against later Arc samples. A same-window linear Kalman filter had 22.87 cm RMSE, a gain of about 1 mm. Across 43 deliveries with an injected 10 m/s velocity jump at the marker, the split line fits and a marker-reset Kalman filter recovered the full injected change. Continuous filtering recovered a median 59% in the 45 ms window and 86% in the 75 ms window. [Kalman benchmark](benchmark_arc_kalman.py) |
| Keep the current detector and treat the 10 ms acceleration merge as an offline candidate. | Position-based PELT, with penalties selected on other sessions, resolved 0 of 432 injected pairs at 10–40 ms spacing. Lower penalties generated candidates in quiet flight. At 20 ms, the 10 ms acceleration merge recovered both injected events in 35 of 72 trials, compared with 0 of 72 at the current merge setting. Each of the 35 returned exactly two candidates, and both acceleration settings produced zero candidates in 36 quiet-flight controls. Shortening DSCM's merge produced extra candidates every time it matched both injected events. [PELT benchmark](benchmark_arc_pelt.py) |

The forecast errors measure agreement with later sensor readings. The Kalman
impact check and PELT benchmark used changes injected into recorded sensor
traces. The real export has no independently timed contact pairs, and reviewer labels provide
delivery-level contact order only. These results support keeping the current
configuration for experimental use. Match accuracy, score calibration and the
timing of real close contacts still require independent references.

For the demo, use the saved model and keep its `UNCERTAIN` outputs visible.
The score is uncalibrated. For a live comparison, save the frozen predictions
before joining the reviewer labels. Evaluate a shorter acceleration merge on
independently timed contact pairs before changing the default. The two
benchmarks read the supplied `lbw.sqlite` snapshot from the repository root and
write their results to the specified directories. The snapshot is distributed
separately from the repository. Run these commands from the repository root.

```powershell
python arc-lbw-hackathon/benchmark_arc_kalman.py arc-lbw-hackathon/outputs/benchmarks/kalman
python arc-lbw-hackathon/benchmark_arc_pelt.py arc-lbw-hackathon/outputs/benchmarks/pelt
```

### Clipping-aware detection and footage review

The real-footage follow-up checked whether the detector was merging two
qualifying peaks or missing a rise before the merge step. Both phones and their
audio were reviewed for the seven deliveries labelled bat-then-pad. The existing
detector produced identical peak times within ±150 ms of the Arc contact marker
at 10 ms and 25 ms on all seven. The footage yielded zero independently timed
bat-and-pad pairs. Delivery 46 had two sharp sounds 16.6–17.3 ms apart on the
phones. The bat and pad overlapped at the deflection, leaving the sources of
the sounds unresolved.

On delivery 46, the raw acceleration rose again 16.1 ms after the detected peak
and then clipped on all axes. The rolling median followed the clipped values,
leaving the second rise below threshold. The offline benchmark excludes samples
at the near-rail threshold from the rolling median. It preserves the existing
detection threshold for each contiguous section and uses the original median
when too few unclipped samples are available. Samples at the rail can still
contribute to a candidate. With six unclipped samples required, the 10 ms
setting found peaks 109.9 and 126.0 ms after Arc's bounce marker. The 25 ms
setting grouped both rises into one candidate. The differences in the waveform
support reviewing 46 as a possible pair, with the two contact surfaces still
unresolved. [Clipping benchmark](benchmark_arc_clipping.py)

Across the other 63 deliveries with a contact marker, the six-sample, 10 ms
setting raised the candidate count from **54 to 65** within ±50 ms of the
marker. Eleven deliveries had a new group with no threshold-crossing sample
shared with an original group. Both baselines produced zero candidates in 36
quiet-flight windows from the PELT comparison and in 58 longer guarded
pre-bounce intervals. These sets overlap and come from the historical snapshot.
The false-positive rate near batter contact remains unmeasured.

| Deliveries with a new group | Footage finding |
|---|---|
| **8, 25** | Likely recovered pad strikes. The ball deflected off the front pad with the blade clear in both cases. The bounce timing checks are below. |
| **66** | Likely low contact near the blade and front boot. The surface is obscured, and Arc has no pitch-bounce marker for a local timing tie. |
| **9, 36** | Pad strikes were visible. Differences between the clip and Arc timing leave the added peaks unpaired. |
| **28** | The added peak coincides with Arc's pitch-bounce marker, about 35 ms before its generic contact marker. Treat it as a likely pitch bounce. |
| **52, 60** | Delivery 52 shows one resolvable deflection and one dominant sound. Its added peak is 12 ms after the original and could be part of the same response. The delivery 60 candidate occurs after the initial deflection as the ball drops toward the turf. |
| **41, 75, 76** | The footage and clock alignment leave the added peaks unresolved. |

#### Bounce alignment for deliveries 8 and 25

The review used the pitch bounce as the timing landmark before comparing the
added peak with the visible pad strike. Times in seconds are video presentation
timestamps within each source clip. Audio intervals measure arrival at each
phone, with uncertainty from the different sound paths from the pitch and pad.

- **Delivery 8.** The behind-bowler clip shows the pitch bounce outside both
  phone views. The iPhone 15 and iPhone 17 recorded a weak shared pulse at
  99.8965 s and 99.8975 s, respectively, 351 and 350 ms before the pad-strike
  sound. Arc's added peak is 353.0 ms after its bounce marker. This supports
  the pairing if the weak pulse was the pitch bounce.
- **Delivery 25.** The iPhone 15 frames bracket the pitch bounce at
  4.788–4.821 s and the pad strike at 4.905–4.938 s. The nominal clock map
  placed the bounce about 1.70–1.73 s too early. Aligning to the visible
  bounce and allowing for the 4.8 ms interval from Arc's bounce marker to
  its first clipped bounce sample projects the added peak to 4.898–4.937 s.
  The peak falls on a clipped plateau. The initial acceleration rise gives
  a better timing bracket of about 100–110 ms after the estimated physical
  bounce, consistent with the 103–106 ms audio intervals across both phones.

Use deliveries 8 and 25 as examples of likely first pad-contact recovery,
with 25 the stronger visual timing reference. The six-sample, 10 ms variant
now runs as parallel evidence when raw acceleration is supplied. The demo
decision still uses the existing baseline, merge window and classifier settings.

#### Parallel evidence and decision replay

The candidate output reports an onset interval and records plausible pitch
bounces, later turf bounces and continuations for review. Delivery 46 has two
candidate rises separated by 16.1 ms. The second carries a possible continuation
flag and neither has an independently verified batter-contact interval. The
six-sample, 10 ms benchmark added 11 candidates across 63 other contact windows
and produced zero candidates in 58 guarded pre-bounce windows and 36 quiet
controls. The increase measures candidate sensitivity. Independent labels are
needed to measure precision at batter contact.

There are 37 scorable archived delivery-level labels from the 68-delivery
replay and zero independent contact-time references. All 13 bat-first
references come from one session.

| Decision on the same 37 archived labels | Correct | Wrong | Abstained |
| --- | ---: | ---: | ---: |
| Frozen model | 13 | 4 | 20 |
| Clipping-aware candidates alone | 0 | 0 | 37 |
| Frozen model with exactly one non-bounce candidate | 8 | 1 | 28 |
| Geometry-assisted | 0 | 0 | 37 |

Neither rule that made a call miscalled an archived bat-first delivery as
pad-first. The gated rule gave up five correct calls while avoiding three
wrong calls. The geometry path had no verified inputs. The replay is
descriptive and selects no replacement rule.

For the next paired study, use the [capture and blind-review protocol](COLLISION_CAPTURE_PROTOCOL.md)
and [reproducible contact evaluator](README.md#parallel-contact-evidence-and-held-out-evaluation).
Keep whole sessions untouched for the final comparison. Select the rule
with the most correct calls within the agreed limits of 10% wrong among
calls made and 5% of all bat-first deliveries called pad-first, using
95% Wilson upper bounds. The study currently has no new synchronized
captures or held-out result.

## Paired live contact evaluation

The frozen bundle compares seven-input thresholds 0.58 and 0.65 and four-input threshold 0.65. Use the same normalized Arc JSONL shape as live_arc.py. Save predictions before joining independent reviewer labels. From the repository root:

```powershell
python arc-lbw-hackathon/compare_live_settings.py predict arc-lbw-hackathon/outputs/live_comparison_models.json --input arc-live.jsonl --output arc-live-paired.jsonl
python arc-lbw-hackathon/compare_live_settings.py score arc-live-paired.jsonl arc-live-review.csv
```

Omit --input to read live JSONL from stdin. The label CSV needs delivery_id and reviewer_first_contact. Use BAT_FIRST or PAD_FIRST for resolved labels, and reviewer_disagreement=True to exclude a disputed label. The report lists unresolved joins, correct and wrong calls, abstentions, and the count, rate and IDs for bat-first deliveries called pad. The rate denominator includes every paired reviewer-labelled bat-first delivery, including model abstentions.

The fourth setting, full_058_trajectory_gate, follows 0.58 except when it would promote an uncertain 0.65 outcome to pad-first. Such promotions require a passing Arc trajectory fit. To enable the check, include contact_trajectory_samples on the normalized Arc JSONL record. Each sample has t_ms on the contact_t_ms clock, xyz_m as a three-number array, and is_valid_location as a boolean. Supply only samples from the contact marker's ball tag in source index order. Include up to 75 ms before and after the marker so the existing 45 ms and 75 ms fits can be compared. Missing samples or an unsuccessful fit leave the promotion uncertain. The saved prediction includes trajectory_gate_status.

The fifth setting, full_058_peak_trajectory_gate, retries failed marker-centred checks at the nearest detected acceleration peak within 25 ms. Supply contact_acceleration_peaks_ms as timestamps from the contact marker's ball tag on the same clock. Include up to 100 ms of position samples either side of the contact marker so a shifted fit still has its full 75 ms window. Both fit windows must pass the same quality check on retry. If no eligible peak is supplied, a failed marker-centred check stays uncertain.

### Showcase visualiser with a live Arc feed

Start the local showcase in the repository root with:

```powershell
python arc-lbw-hackathon/demo_server.py --live arc-live.jsonl
```

Open http://127.0.0.1:8765/. The page waits for the feed and follows new deliveries as complete newline-terminated JSON objects are appended. For a full flight plot, include optional trajectory_samples as validated Arc positions on the release clock. The separate contact_trajectory_samples and contact_acceleration_peaks_ms fields supply the two trajectory checks. Use the five-setting scorer above to join independent reviewer outcomes after prediction capture. Open outputs/arc-contact-demo.html for the standalone historical showcase, including the camera evidence.
