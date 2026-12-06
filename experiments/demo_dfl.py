"""Run the submitted pipeline on an open DFL match and export the data behind the project page.

The dead-ball detector is retrained on the OTHER match (degraded the same way), so the demo match
is never seen in training. Smart Tagging does not exist for DFL, so only two clues vote here.

  python experiments/demo_dfl.py TEST.npz TRAIN.npz OUT.json

Each .npz holds ball (n,2), xy (n,24,2), team (n,24), label (n,) with 0=H 1=A 2=D, period (n,).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import make_submission as ms  # noqa: E402
import possession_metrics as pm  # noqa: E402

FPS = ms.FPS
BALL_GAPS = {True: (3.0, 20.0), False: (15.0, 7.4)}   # (mean gap s, mean visible s): live / dead
DROP_FRAC, DROP_BLOCK = 0.07, 50


def load(path):
    z = np.load(path)
    team = z["team"][0].astype(int)
    xy = z["xy"].astype(np.float32)
    xy[:, team < 0, :] = np.nan
    return z["ball"].astype(np.float32), xy, team, z["label"].astype(np.int8), z["period"].astype(int)


def degrade(ball, players, alive, seed):
    """Ball gaps as a two-state Markov chain (longer when play is dead) and dropped player blocks."""
    rng = np.random.default_rng(seed)
    n = len(ball)
    u = rng.random(n)
    gap = np.zeros(n, bool)
    missing = False
    for i in range(n):
        g, v = BALL_GAPS[bool(alive[i])]
        if u[i] < 1.0 / ((g if missing else v) * FPS):
            missing = not missing
        gap[i] = missing
    b = ball.copy()
    b[gap] = np.nan
    nb = -(-n // DROP_BLOCK)
    drop = np.repeat(rng.random((nb, players.shape[1])) < DROP_FRAC, DROP_BLOCK, axis=0)[:n]
    p = players.copy()
    p[drop] = np.nan
    return b, p


def blocks_of(period):
    out = []
    for k in sorted(set(period.tolist())):
        idx = np.flatnonzero(period == k)
        out.append((k, int(idx[0]), int(idx[-1])))
    return out


def train_detector(ball, players, dead):
    X = ms.dead_features(ball, players)
    ok = np.flatnonzero(~np.isnan(X).any(axis=1))[::10]
    mu, sd = X[ok].mean(axis=0), X[ok].std(axis=0) + 1e-9
    w = ms.fit_newton((X[ok] - mu) / sd, dead[ok].astype(float))
    return w, mu, sd


def detect(ball, players, w, mu, sd):
    X = ms.dead_features(ball, players)
    ok = ~np.isnan(X).any(axis=1)
    p = np.full(len(ball), np.nan)
    Xn = (X[ok] - mu) / sd
    p[ok] = 1.0 / (1.0 + np.exp(-np.clip(np.column_stack([Xn, np.ones(len(Xn))]) @ w, -30, 30)))
    return pd.Series(p).rolling(25, center=True, min_periods=5).mean().to_numpy()


def median_speed(players):
    n = len(players)
    disp = np.full(players.shape[:2], np.nan, np.float32)
    disp[ms.HW:n - ms.HW] = np.linalg.norm(players[2 * ms.HW:] - players[:n - 2 * ms.HW], axis=2)
    v = disp / (2 * ms.HW / FPS)
    v[v > ms.VMAX] = np.nan
    return np.nanmedian(v, axis=1)


def runs(a):
    return int(1 + np.count_nonzero(np.diff(a)))


def main():
    test_path, train_path, out_path = sys.argv[1:4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tb, tp, tt, tl, _ = load(train_path)
        tb, tp = degrade(tb, tp, tl != 2, seed=101)
        w, mu, sd = train_detector(tb, tp, tl == 2)

        ball_clean, players_clean, team, label, period = load(test_path)
        n = len(label)
        ball, players = degrade(ball_clean, players_clean, label != 2, seed=100)
        blocks = blocks_of(period)
        ps = detect(ball, players, w, mu, sd)
        dead = ms.dead_mask(ps, blocks, n)
        e_track = ms.track_evidence(ball, players, team)
        e_shape = ms.shape_evidence(ball, players, team, blocks)
        e_tag = np.zeros((n, 2))
        pred = np.full(n, pm.X, np.int8)
        for _, a, b, path in ms.decode(e_track, e_shape, e_tag, dead, blocks):
            pred[a:b + 1] = path
        # frame-by-frame vote, the strawman the decoder replaces
        e = (e_track * ms.K_TRACK + e_shape * ms.K_SHAPE) / FPS
        vote = np.where(dead, 2, np.where(e[:, 0] >= e[:, 1], 0, 1)).astype(np.int8)
        speed = median_speed(players)

    gt = label.copy()
    for _, a, _b in blocks[1:]:
        gt[a] = pm.X
    r = pm.evaluate(gt, pred, bootstrap_n=0)
    alive = label != 2
    stats = {
        "ball_missing_live": float(np.isnan(ball[alive, 0]).mean()),
        "dead_share_truth": float((label == 2).mean()),
        "dead_share_pred": float(dead.mean()),
        "dead_agreement": float((dead == (label == 2)).mean()),
        "team_acc_live": float((pred[alive & ~dead] == label[alive & ~dead]).mean()),
        "spell_f1": float(r["spell_f1_mean"]),
        "macro_f1": float(r["macro_f1"]),
        "n_truth": int(r["n_gt_spells"]), "n_pred": int(r["n_pred_spells"]),
    }

    # one-second summary of the first half, for the timeline and the speed chart
    _, a0, b0 = blocks[0]
    sec = np.arange(a0, b0 + 1, FPS)
    timeline = {
        "truth": label[sec].tolist(), "pred": pred[sec].tolist(), "vote": vote[sec].tolist(),
        "dead_prob": [None if np.isnan(x) else round(float(x), 3) for x in ps[sec]],
        "speed": [None if np.isnan(x) else round(float(x), 2) for x in speed[sec]],
        "runs": {"truth": runs(label[a0:b0 + 1]), "pred": runs(pred[a0:b0 + 1]),
                 "vote": runs(vote[a0:b0 + 1])},
    }

    # a 75-second clip at 5 fps from the first half: one stoppage of 8 to 25 s, and the most
    # changes of possession during play
    d = np.diff(np.concatenate(([0], (label == 2).astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    best, pick = -1, None
    for s, e_ in zip(starts, ends):
        if not (a0 + 300 * FPS < s < b0 - 60 * FPS and 8 * FPS < e_ - s < 25 * FPS):
            continue
        w0 = s - 45 * FPS
        seg = label[w0:w0 + 75 * FPS]
        live = seg[seg != 2]
        changes = int(np.count_nonzero(np.diff(live)))
        if changes > best:
            best, pick = changes, s
    c0, c1 = pick - 45 * FPS, pick + 30 * FPS
    idx = np.arange(c0, c1, 5)
    rnd = lambda a: [None if np.isnan(x) else round(float(x), 1) for x in a]  # noqa: E731
    clip = {
        "fps": 5, "team": team.tolist(),
        "players": [[rnd(players[i, k]) for k in range(players.shape[1])] for i in idx],
        "ball": [rnd(ball[i]) for i in idx],
        "truth": label[idx].tolist(), "pred": pred[idx].tolist(),
        "dead_prob": [None if np.isnan(x) else round(float(x), 3) for x in ps[idx]],
        "speed": [None if np.isnan(x) else round(float(x), 2) for x in speed[idx]],
    }
    with open(out_path, "w") as handle:
        json.dump({"stats": stats, "timeline": timeline, "clip": clip}, handle, separators=(",", ":"))
    print(json.dumps(stats, indent=1))
    print("written:", out_path, os.path.getsize(out_path), "bytes")


if __name__ == "__main__":
    main()
