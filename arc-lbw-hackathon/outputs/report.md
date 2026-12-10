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
