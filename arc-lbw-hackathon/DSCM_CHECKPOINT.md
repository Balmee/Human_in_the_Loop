# Directional Sequential Collision Model checkpoint

## Changes

- Added `directional_sequential_collision.py` as an independent movement-event
  screen. It fits local pre/post velocity vectors over multiple samples and
  bounds slope error using the configured 5 cm position-error bound.
- Added geometry-gated contact ordering. Candidate movement events keep identity
  `UNKNOWN`; PAD_FIRST/BAT_FIRST is returned only for two verified, time-separated
  geometry contacts. Overlapping intervals abstain.
- Kept pinhole projection, viewing-ray construction and batter-relative lateral
  normalization independently callable.
- Screened the supplied SQLite trajectories into
  `outputs/tables/dscm_development_screen.csv`; the run manifest is
  `outputs/directional_sequential_model.json`. A standalone, filterable demo is
  `outputs/dscm-showcase.html`.

## Verification

Run from the repository root:

```powershell
python arc-lbw-hackathon/directional_sequential_collision_check.py
python arc-lbw-hackathon/directional_sequential_collision.py
```

The synthetic engineering checks pass for one and two movement changes,
separated contact order, overlapping-contact abstention, handedness mirroring,
projection and viewing rays. The supplied-data screen covered 68 deliveries:
64 had enough samples to screen and four did not. This is a data-coverage result,
not contact-order accuracy.

## Fit status and limitations

No supervised contact-order fit was made. The development labels name delivery
order but do not provide separately timed movement events; the available footage
does not provide verified bat/pad geometry in the sensor coordinate frame. Fitting
contact identity from movement direction alone would contradict the DSCM design
requirements. The module therefore remains independent and does not change Arc's
existing outputs. Candidate changes are not confirmed impacts, and no live result
is calibrated.

## Proposed next sequence

Review candidate windows against synchronized video, establish metric calibration
and batter-relative axes, and register measured bat/pad geometry. Then collect
verified event timestamps across both contact orders and sessions before fitting
or evaluating a contact-order model on a held-out session.
