# Experiments

Research log behind `src/make_submission.py`. None of these scripts is needed to reproduce the
submission. Run them from the repository root, e.g. `python experiments/diagnostics.py`.
Scripts marked **DFL** need the open IDSSE matches (J03WPY, J03WOY) in `data/external/`.
Code comments and console output in this folder are in French.

## Diagnostics of the provided match (no ground truth)

| script | question |
|---|---|
| `diagnostics.py` | How often is the ball missing? How many players are tracked? |
| `diagnostics_tagging.py` | How well does Smart Tagging cover the match, and which way does its `Team` tag point? |
| `diag_margin.py` | How often does the nearest player agree with the tag possessor, by distance and margin? Source of the `AGREEMENT` table. |
| `diag_shape.py` | Does collective team shape alone predict the possessor? |
| `diag_dead.py`, `diag_dead2.py` | What does a stoppage look like in the tracking around set pieces? |
| `diag_breaks.py` | Abnormal intervals inside the halves: ball gaps, collective stillness. |
| `sweep.py` | Predicted possession durations as the evidence weight changes. |
| `inspect_frame.py`, `check_units.py` | Quick looks at raw coordinates and units. |

## Possession model, version by version

| script | version |
|---|---|
| `predict.py` | v1: two-state (H/A) Viterbi on nearest-player evidence |
| `predict_v2.py` | v2: evidence weighted by distance **and** margin between the teams |
| `predict_v3.py` | v3: adds the collective-shape model and Smart Tagging priors |
| `predict_v4.py` | v4: three states (H/A/D) with a learned dead-ball detector |
| `predict_v4b.py` | v4b: two stages, dead ball first, then H/A inside each live phase |
| `predict_v5.py` | v5: v4b with the dead-ball detector v2, the method frozen in `src/` |

## Transfer from open data (DFL)

| script | purpose |
|---|---|
| `test_figshare.py`, `dfl_cache.py`, `inspect_open.py` | Load the open DFL matches and cache them in metres. |
| `dfl_dead.py` | Detect dead ball from collective player motion only. |
| `dead_transfer.py` | Train on DFL, apply to the hackathon match; one sanity check on the public 5 minutes. |
| `bench_dfl.py` | Full pipeline on a degraded DFL match, scored with the official tool. |
| `bench_dead2.py`, `bench_stops.py` | Dead-ball detector v2 and its ablation. |
| `bench_weights.py` | Nearest-player weights calibrated on DFL instead of tags. |
| `eval_nearest.py`, `eval_learned.py`, `eval_confidence.py`, `eval_cross_match.py` | Nearest-player vs learned models, confidence, cross-match generalisation. |
| `freeze_detector.py` | Trains the final detector and writes `models/dead_detector.json`. |
| `demo_dfl.py` | Runs the submitted pipeline on one open match (detector retrained on the other) and writes `docs/demo.json` for the project page. |
