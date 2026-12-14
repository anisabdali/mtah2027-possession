# Who has the ball? Frame-by-frame possession from automatic tracking

A model that says which team has the ball, 25 times a second, using only automatic player and ball
tracking, even when the ball itself is not tracked.

**[Live demo: replay and interactive charts](https://anisabdali.github.io/mtah2027-possession/)**

[![Replay of an open Bundesliga match with true and predicted possession](docs/og.png)](https://anisabdali.github.io/mtah2027-possession/)

## Results

- **86% of in-play frames** get the right team on an open Bundesliga match the model never trained on.
- The stoppage detector, which reads player movement alone, agrees with the official stoppage data
  on **94% of frames** in the first half of an open match it never saw.
- A full match (199,319 frames) runs in one command, about 300 lines of NumPy and pandas, with no hand labels.

## The problem

The data is one full LaLiga match (FC Barcelona vs Athletic Club), provided by Metrica Sports for the
More Than A Hack 2027 data challenge. Every one of the **199,319 video frames** must be labelled home
possession (`H`), away possession (`A`) or dead ball (`D`). The only inputs are automatic, uncorrected
tracking and automatic tactical tagging: tracks break, identities switch, and **the ball is missing on
41% of graded frames**. Results are scored with `spellF1`, which counts whole possessions rather than
individual frames, so labels that flicker between teams are penalised.

Every label comes from an algorithm. Nothing is annotated by hand, and the public 5-minute ground
truth was used once as a sanity check, never to choose parameters.

## Approach

```mermaid
flowchart LR
    T[Automatic tracking<br/>players + ball] --> DB[1. Dead-ball detector<br/>logistic model on<br/>collective motion]
    DFL[(Open DFL matches<br/>tracking degraded<br/>to match ours)] -. trained on .-> DB
    DB --> LP[Live phases]
    T --> E1[Nearest player<br/>distance + margin]
    T --> E2[Team-shape model<br/>self-trained on<br/>pseudo-labels]
    ST[Smart Tagging] --> E3[Phase priors]
    LP --> V[2. Viterbi decoder<br/>H / A with a<br/>switching cost]
    E1 --> V
    E2 --> V
    E3 --> V
    V --> OUT[frame,label CSV]
```

1. **Dead ball first.** A logistic model reads collective player motion (median and upper speeds, the
   share of slow players, over left and right time windows) together with ball-visibility signals,
   and outputs the probability that play is stopped. When play stops, the whole team slows down,
   so the detector works even while the ball is not tracked. It was trained on two open Bundesliga
   matches whose tracking I degraded (ball gaps, dropped players) to look like the challenge data.
   Its weights (18 features plus a bias) are frozen in [`models/dead_detector.json`](models/dead_detector.json).
2. **Possession inside each live phase.** A two-state Viterbi decoder combines three sources of evidence:
   - **Nearest player to the ball**, weighted by how reliable that signal is for a given distance and
     margin between the two teams.
   - **Collective team shape** (block positions, spreads and velocities). A logistic model is trained
     per half on automatic pseudo-labels from frames where the ball is clearly at one player's feet,
     so it can still vote while the ball is invisible.
   - **Smart Tagging phase priors** (build-up, progression, defending in a given third…).

   A fixed switching cost, set from a prior on mean possession duration, makes the decoder output
   whole possessions instead of labels that flicker. This is what the `spellF1` metric rewards.
3. `X` (abstain) is written only outside the graded halves.

## Reproduce

```bash
python -m pip install -r requirements.txt -r requirements-starter.txt
# put the organisers' data bundle in data/ (or set MTAH_DATA_DIR); it is not redistributed here
python src/make_submission.py --out outputs/submission.csv
python evaluation/validate_submission.py outputs/submission.csv
```

The pipeline is deterministic. With Python 3.13.9, NumPy 2.5.4 and pandas 3.1.0 the output's SHA-256 is
`8aef2c5d7c49ef0cb57ef6f4cb575b63fdfd1c9d48da7bd18835645e2f9ea21f` (other versions may change the hash).
The first run parses the raw tracking (1 to 3 minutes) and caches it in `data/cache/`.

## Repository layout

| path | contents |
|---|---|
| [`src/make_submission.py`](src/make_submission.py) | the whole pipeline, about 300 lines of NumPy and pandas |
| [`models/dead_detector.json`](models/dead_detector.json) | frozen dead-ball detector |
| [`experiments/`](experiments/README.md) | research log: diagnostics, model versions v1 to v5, DFL benchmarks |
| [`evaluation/`](evaluation) | the organisers' scorer, unchanged |
| [`starter/`](starter) | the organisers' loaders, baseline and notebooks |
| [`docs/index.html`](docs/index.html) | project page: replay and charts on an open Bundesliga match |
| [`docs/challenge/`](docs/challenge/README.md) | the organisers' challenge description, rules and data documentation |

## Limitations

- The dead-ball detector is trained on only two open matches from another league and camera setup.
- The switching cost is a single global constant, so very short possessions (quick turnovers,
  one-touch interceptions) tend to be merged into their neighbours.
- When the ball is missing for a long stretch, possession relies on team shape and tags alone,
  which react late to turnovers.
- With more time: a learned sequence model trained on more open matches, and better ball-gap
  interpolation before decoding.

## External data

The dead-ball detector was trained on two matches (J03WPY, J03WOY) of the open IDSSE dataset
(CC BY 4.0). They are not redistributed here; retraining is optional and needs them in `data/external/`.

> Bassek, M., Rein, R., Weber, H., & Memmert, D. (2025). An integrated dataset of spatiotemporal and
> event data in elite soccer. *Scientific Data*, 12(1), 195.

The match data provided by the organisers is licensed for the competition only and is not in this repository.

## Licence

Code: see [LICENSE](LICENSE). The challenge material in `docs/`, `evaluation/` and `starter/` comes from the organisers.
