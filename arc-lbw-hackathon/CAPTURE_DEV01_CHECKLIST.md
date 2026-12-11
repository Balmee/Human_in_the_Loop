# Recording-day checklist for development session 1

Use the 84 rows for `planned-development-01` in the
[operator shot plan](capture_operator_plan.csv). Keep the shot plan and crew log
with the recording team. The reviewers receive the clips, clock mapping and
blank review packet. [Full capture protocol](COLLISION_CAPTURE_PROTOCOL.md)

## Before the first delivery

- [ ] Record the date, venue, crew, Arc tag, camera IDs and settings in the
  crew log. Assign responsibility for the shots, cameras, Arc feed and log.
- [ ] Copy the [manifest template](capture_dev01_manifest.template.json) to
  `study/dev01/manifest.json` under the repo root. Create `study/dev01/clips/`
  for the original clips. Keep the session ID `planned-development-01` and
  split `development` on every row. Store media and working files separately
  from the tracked template.
- [ ] Set two fixed views with overlapping coverage of the ball, blade, pad
  and pitch bounce. Lock lens and camera settings. Play back a test delivery at
  native frame times and check both views for occlusion, blur and dropped frames.
  Confirm the Arc feed has the correct tag, raw acceleration and delivery IDs.
- [ ] Record paired calibration images and separate surveyed controls near
  contact. Save the calibration files under a unique ID. Record the calibration
  results and measure the ball and the relevant bat and pad surfaces.
- [ ] Record timing landmarks before the first block, visible in both views
  and traceable to the Arc clock. Record how video timestamps map onto Arc
  milliseconds and how the crew will measure drift before and after each block.
  If using a pitch bounce as an anchor, record a separate verification landmark.

## During recording

- [ ] Call out or display only the attempt number on camera. Follow the shot
  plan in order and log each attempt against its actual Arc delivery ID and
  clip pair. Keep names neutral, for example `001-a.mp4` and `001-b.mp4`.
- [ ] Retain failed, ambiguous and partial recordings. Log what was visible,
  any interruption and which channels were missing. Give repeats new attempt
  numbers and delivery IDs. Link them to the original attempt in the crew log.
- [ ] At block boundaries, record the timing landmarks and spot-check coverage,
  exposure and native frame times. If either camera moves or its settings
  change, repeat calibration and timing checks before using the new setup.

## Closeout and review handoff

- [ ] Save and back up the raw Arc export, original video, crew log, clock
  mapping and calibration evidence. Check file counts and open both views for
  a sample of deliveries in each block.
- [ ] Fill the copied manifest. Keep every recorded Arc delivery, including
  ambiguous attempts and deliveries with only one view. Use the crew log to
  account for unused slots or attempts that produced no Arc delivery ID,
  and remove those rows from the filled manifest. Add rows for repeats.
- [ ] Verify the fields below, generate the blank review packet, then freeze
  the exact manifest used for predictions and adjudication. Keep intended
  actions and model outputs out of the reviewers' materials.

| Manifest field | What to enter |
| --- | --- |
| `attempt` | Shot plan row number for the recording crew. |
| `delivery_id` | Exact unique Arc delivery ID used in the normalized feed. |
| `session_id`, `split` | Keep `planned-development-01` and `development`. |
| `camera_a`, `camera_b` | Clip file names relative to `study/dev01/clips/`. Leave a missing view as `null`. |
| `sync_error_ms` | Measured nonnegative bound on clock alignment for this delivery or block in milliseconds. Leave `null` when unverified. |
| `calibration_id` | ID of the saved calibration that passed the separate control checks for this setup. Leave `null` when unavailable or unverified. |

Run from the repository root after filling the manifest:

```powershell
python arc-lbw-hackathon/contact_capture.py packet study/dev01/manifest.json study/dev01/blind_review.csv --clips-root study/dev01/clips --split development
```

The command checks that listed clips exist. Give each reviewer a separate copy
of the blank packet and the same two views and clock mapping wherever available.
The second development session and the holdout sessions use their own session IDs.
