# Data audit and sensor mapping

SQLite integrity check passed. The file SHA-256 was unchanged. The three tables contain
68 deliveries, 55,848 samples and 192 video references. Every delivery has samples and exactly
one tag. Each non-null marker joins to exactly one sample by delivery and index and agrees
with the matching event entry. All parsed event points resolve.

| Session | Deliveries | Release markers | Bounce markers | Contact markers |
|---|---:|---:|---:|---:|
| pad | 33 | 33 | 27 | 31 |
| batpad | 35 | 35 | 32 | 33 |

| Tag | Samples | Deliveries (pad / batpad) | p10 / median / p90 interval (ms) | Zero intervals | Rail rows |
|---|---:|---:|---|---:|---:|
| 0011ce000001c561 | 3,066 | 4 / 0 | 0.00 / 5.07 / 10.37 | 536 | 236 |
| 0011ce000001aab9 | 17,867 | 17 / 2 | 3.08 / 5.10 / 7.04 | 824 | 1,900 |
| 0011ce000002bb4e | 30,339 | 12 / 27 | 0.00 / 5.07 / 10.20 | 4,522 | 8,240 |
| 0011ce000001ba55 | 4,576 | 0 / 6 | 3.08 / 5.07 / 6.69 | 2 | 1,066 |

Physical device identity and mounting are unknown for all four tags. Tag and session
category are confounded. All intervals were measured in recorded index order within each
delivery and tag. There are 5,884 zero intervals, no negative intervals and 1,497 intervals
over 15 ms. The largest gap is 80.68 s. There are no duplicate delivery/tag/index keys,
orphan sample rows or missing acceleration or position components.

All location flags are valid. Variance is present throughout, spanning 0.132 to 25.531,
with tag medians between 0.618 and 0.655. Its calibration and relationship to fit noise
remain unverified. The repository README specifies metres, pitch-aligned x, vertical y,
lateral z and stumps at x = 0. It documents about 0.125 acceleration units per g.
The observed axis range is -2.0 to +1.9921875, and 11,442 rows (20.5%) reach the configured
near-rail threshold of 1.98 on at least one axis. Stored magnitude exactly matches the
Euclidean norm of the stored axes in this audit. Gravity handling and orientation are
unconfirmed.

The database has four coach notes, including opposing contact-order descriptions for
deliveries 36 and 38. Label and venue are null throughout. The extra deliveries described
in the repository README are absent from this snapshot. The JSON events contain tracked
release, bounce, contact, net and wicket markers. The contact marker gives a sample
reference; its contact definition and independent accuracy are unverified.

## Video timing

All 192 videos exist and probe successfully across 67 deliveries. Subtract the documented
phone clip first-frame tracking timestamp from the sensor timestamp to obtain an initial
elapsed time. It lies within the file for 61 of 61 available contact offsets on each
phone camera. For the untrimmed app camera, subtraction using the available app recording
start puts only 23 of 60 contact offsets inside the file. Treat app alignment as unverified.

Ten side-on contact sheets were generated. Spot checks on deliveries 3, 36, 43 and 76
were inconclusive. Deliveries 43 and 76 show activity inconsistent with a clear strike
at the predicted time, so being inside the file is insufficient to validate the offset.
The contact sheets are sampled at 20 fps for triage. Reviewing native frames and another
angle with an independent sync landmark is needed before timing or order can be verified.

## Computer vision feasibility and validation

The revised workflow probed all 192 clips for size, rate, duration and frame count.
Both phone views are 1920 x 1080 at roughly 60 fps (about 16.7 ms between frames).
The 63 behind-bowler clips are 1080 x 1080 at roughly 60 fps. Phone counts come from
the container; behind-bowler frames were counted by decoding. The estimated phone
offset places 638 of 663 unique sensor windows inside at least one phone clip, yielding
1,266 camera/event pairs. The remaining 25 windows have no usable phone offset.
These are coverage counts based on file bounds. Frame-level synchronisation and the offset
error remain unknown.

The separate candidate review sheets decode 12 consecutive source frames around the
estimated sensor event. Delivery 38, event 1 shows the blue ball approaching the front leg
and reappearing nearby. The wide shots are adequately lit for the action, but the ball is
small and the bat and pad overlap around the frames that matter. The two angles did not
resolve which surface was struck first. The annotation is `AMBIGUOUS`. A manual zoomed
review with a verified clock offset remains the most promising route for this footage.
Automated ball/bat/pad tracking is deferred for the hackathon because the contact sequence
could not be confirmed in the pilot.

The initial review yielded no verified labels. See the follow-up below for the
native-frame timing and contact review.

## Native-frame timing and contact review

Decoded presentation timestamps were measured from the first displayed frame.
The first pitch bounce was selected as a landmark separate from batter contact.
The visible brackets lead the database bounce markers by about 2–39 ms on delivery 38
and 5–42 ms on delivery 51 across the two views. The nearby raw acceleration changes
occur several milliseconds after the tracker bounce markers, so using those as anchors
does not remove the discrepancy. Marker error, sensor timestamp timing and camera clock
offset cannot be isolated from this check. No global correction was applied.
[Per-camera timing brackets](tables/video_sync_landmarks.csv)

| Delivery | Two-angle contact review | Validation use |
|---:|---|---|
| 36 | The mapped frames do not show a resolvable strike | Unavailable |
| 38 | Deflection beside overlapping bat and pad | Ambiguous |
| 40 | Ball reverses at the lead knee roll, clear of the blade in the side-on view | Video-confirmed pad-only for the delivery comparison |
| 51 | Ball disappears at the batter and emerges beyond the legs | Ambiguous |

Delivery 40 is the single video-confirmed pad-first reference. The sensor output was
`UNCERTAIN`, so the delivery comparison records one abstention. The pitch bounce is
outside the phone views on this delivery and no separate clock anchor was established.
The contact time therefore remains unverified in the sensor clock. The remaining
67 deliveries are excluded from contact-order evaluation (2 ambiguous and 65
unavailable). There are zero eligible event-time comparisons and no accuracy or
confusion-matrix claim. The video label was assigned from the two clips independently
of the sensor output, coach note and session category. It has not been reviewed by
a second annotator. [Delivery validation](tables/video_delivery_validation.csv)

## Delivery 40 timing follow-up and four-delivery batch

Delivery 40's release and first bounce are outside both phone views. The ball remains
in motion through the tracked net marker at 3.487 s. It then leaves the views without
a clearly identifiable impact at the later raw acceleration change near 3.992 s.
The pad strike remains a delivery-level reference with no independent sensor-clock
timestamp. [Landmark review](tables/video_sync_landmarks.csv)

Both phones were reviewed frame by frame for deliveries 4, 9, 11 and 12. In deliveries
4 and 12 the ball deflects at the front pad while the bat stays above the ball path.
Both were recorded as `PAD_ONLY` from the footage. Deliveries 9 and 11 have no
resolvable strike at the mapped time and are `UNAVAILABLE`. These were single-reviewer
video assessments independent of the coach notes, session categories and sensor outputs.

On delivery 4 the visible bounce occurs 53–90 ms earlier than the tracker bounce
marker across the two brackets. A raw acceleration change at 3.408–3.424 s is much
closer to the visual bounce, but the two timing references disagree. On delivery 12,
the visible bounce brackets contain both the tracker marker and the nearby clipped
acceleration change. This supports local alignment at roughly frame resolution,
with no exact sensor-clock contact time assigned.

All three video-confirmed pad-only deliveries (4, 12 and 40) received `UNCERTAIN`
from the sensor prototype. All three comparisons are abstentions. The other 65
deliveries are excluded and zero timed contact matches are eligible for formal
evaluation. [Delivery validation](tables/video_delivery_validation.csv)

## Bat-first review and delivery 12 interval check

Both phone views were reviewed around the mapped strike for deliveries 42, 44, 46,
48, 49 and 52. Deliveries 42, 46 and 49 were ambiguous. The tighter native-frame
crops for 49 show that the ball reaches the adjoining blade edge and lead pad, but
the frames do not separate first contact. Deliveries 44, 48 and 52 had no resolvable
strike in the examined windows. The six reviews yielded no verified bat-first label.
[Review annotations](tables/video_annotations.csv)

For the independently video-verified pad-only delivery 12, use native frames
204–206 as the bounce bracket and 208–213 as the conservative contact bracket in
each phone view. On the sensor side, use the interval from sample 328 to 329, when
recorded magnitude rises from 0.34 to 3.20 around the bounce. Subtract the video
bounce interval from the video contact interval and add the sensor bounce interval.
This assumes the visual bounce and the sensor onset describe the same physical
event and that any clock-rate difference over the short interval is negligible.
Both camera bounds are computed from decoded presentation timestamps. Their
intersection is 33.4–158.3 ms after sample 328.

Only sensor event 2 overlaps both camera bounds. Its padded window is 85.0–119.7 ms
after sample 328, and its above-threshold core is 99.0–108.2 ms. The candidate is
clipped. This is one local timing-consistency check for a pad strike, with an interval
roughly 125 ms wide. There is no exact contact timestamp or bat-versus-pad performance
estimate. The formal point-timestamp comparison still excludes this delivery and the
sensor contact-order output remains `UNCERTAIN`.
[Interval comparison](tables/delivery_12_interval_comparison.csv)

## Delivery 12 3D reconstruction feasibility

I inspected cropped native frames 205–215 from both phones. The ball approaches
the front pad. In the iPhone 15 view it reaches the pad's outline near frame 210
and then moves away. In the iPhone 17 view it appears against the front pad by
frame 211. The blade stays visibly above the path in both sequences. This supports
the existing video-only `PAD_ONLY` label. Frame times are relative to each clip
and the views have no verified sub-frame alignment.

No camera intrinsics, lens distortion, poses, or surveyed shared 3D reference
points were identified in the supplied workspace. As a feasibility check,
I matched static image features with SIFT across the two angles at frame pairs
205, 210 and 215, excluding the batter region. The mutual match test produced
1–2 candidate pairs at a 0.72 ratio threshold and 6–8 at 0.80. These are unverified
image matches. They did not establish a dependable stereo solution or metric
scale. The visible stumps can help check a calibration, but they do not supply a
verified calibration of both cameras in this recording.

The 3D sweep is therefore `UNCERTAIN` for both pad intersection and blade
clearance. No metric reconstruction, clearance distance, or collision time was
produced. A calibrated stereo pair or camera intrinsics and enough verified,
well-distributed reference points would let us triangulate and check the fit by
reprojecting held-out landmarks before evaluating the collision.
[Stereo diagnostic](tables/delivery_12_stereo_feasibility.csv)

### Whole-set 3D readiness

All 68 supplied deliveries are included in the stereo inventory. Sixty-three have
both phone clips, 60 have a tracked contact marker inside both clips, and 62
have at least one bounce or contact marker with an overlapping review window.
These counts use video metadata. A marker lying inside both files does not
establish frame synchronisation or a visible collision. For each shared window,
the screening script decodes a nominal frame pair and counts candidate static
matches after excluding the central action region. The app behind-bowler videos
remain outside this stereo pair because their clock mapping is unverified.

No verified metric camera geometry, reliable frame synchronisation, or registered
moving bat/pad volumes were available to run a measured collision sweep on any of
these deliveries. The demo's synthetic sweep results are separate from this
readiness audit and the frozen live model. Delivery 40 appears in the footage
inventory only. Its label remains disputed and excluded from the model.
[Per-delivery stereo readiness](tables/stereo_dataset_feasibility.csv)

### Stump-plane and bounce alignment attempt

On delivery 12, the target stumps were visible in both frame-80 views. I marked
the three visible stump tops and bases and fitted the stump plane separately in
each camera using nominal height and provisional post-centre spacing. The
in-sample residuals were 0.74 px and 0.24 px. All six reference points are
coplanar, so those residuals only describe the fit on the wicket plane. The
images show multiple training-lane markings and movable wickets. I could not
verify common crease intersections at known offsets from the target wicket in
both views. No out-of-plane control points or lens calibration were established.
[Stump-plane fit](tables/stump_plane_calibration_probe.csv)

For deliveries 4, 12, 38 and 51, I subtracted the bracketed bounce time in the
iPhone 17 clip from that in the iPhone 15 clip. All four possible offset ranges
were about 67 ms wide. Delivery 12 gives −29.933 to +36.767 ms. These ranges can
locate a review window, but cannot establish the frame pairing needed to
distinguish contacts a frame apart. No point offset was imposed.

The full-set gate evaluated footage availability, contact-window coverage and
bounce timing. Five deliveries lack a second phone view. Three more lack a
two-view contact window. The remaining 60 lack verified metric calibration and
contact-frame sync. Zero passed for a measured collision sweep, so the collision
result remains unavailable for all 68. [Collision gate](tables/stereo_collision_gate.csv)

### Delivery 12 calibration from Arc's 3D ball track

I matched ball centroids in both phone views to interpolated Arc positions.
For each camera I searched clock offsets consistent with the visible bounce
bracket and the Arc bounce-onset sample interval. I fitted a provisional camera
projection to ten pre-contact points, held out two pre-contact points, and kept
the four frames around and after contact out of camera fitting.

The approximate image-space bounce estimates differed by 7.7 ms between
phones. Their accuracy remains unverified. The bounce constraints still allow
about 42 ms of camera-to-Arc offset in each view before choosing a fit. The
provisional projections missed the held-out pre-contact points by 36.7 px RMS
on iPhone 15 and 32.8 px on iPhone 17. On the excluded contact frames, the
residuals were 29.9 px and 59.3 px RMS. The ball-track fit did not establish
calibration precise enough to test blade clearance or pad contact.

Using Arc positions as control points also ties this calibration to the
accuracy of the Arc tracker. It could support offline geometry alongside
independent video labels, with separate checks of the camera solution. No
delivery was promoted through the 3D gate from this pilot, so no measured
collision sweep ran. [Camera probe](tables/delivery_12_arc_camera_probe.csv)
· [Frame correspondences](tables/delivery_12_arc_camera_pairs.csv)

### Reviewer reconciliation and follow-up on omitted deliveries

The supplied `ball connection.txt` is the reviewer reference for contact order
on 38 deliveries. It confirms 24 pad-first and 14 bat-first labels, including
seven bat-then-pad sequences. Delivery 40 remains disputed because the previous
visual interpretation differs. The source provides no sensor-clock contact times.

For the 30 omitted deliveries, 26 had two phone views suitable for screening.
I inspected their extracted frame sequences and, where the local frames did not
resolve the strike, wider context. Four lacked a pair of phone views.
Delivery 4 again showed the ball meeting the lifted pad with the blade above
its path, consistent with the existing video-only observation. It remains
separate from the reviewer-confirmed set. Delivery 55 had an incoming ball but
its path through the bat/pad region did not establish the first surface.
The other uncertain cases remain unknown. This follow-up produced no new
confirmed training labels and did not change the frozen model.
[Delivery reconciliation](tables/contact_review_reconciliation.csv)
