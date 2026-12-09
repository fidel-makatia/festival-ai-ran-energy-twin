"""Load forecaster: active users per zone 15 min (3 steps) ahead.

Inputs at step t (all known at t): zone, time of day, the zone's counts at t, t-1, t-3, t-6, and the PUBLISHED
schedule (hours to the next scheduled start / end in the zone, inside a scheduled event, hours since the last end).
Unannounced pop-up shows are not in the schedule, so the forecaster can only see them through the counts.
Model: gradient-boosted trees (scikit-learn HistGradientBoosting), trained on the 24 training days only.
Writes 07_agents/forecast.npz: fc[day, step, zone] = predicted count at step + 3, plus accuracy vs persistence.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p, save_json  # noqa: E402

H = 3


def features(cfg, counts, sched):
    """counts (D, K, Z), sched: list per day of {zone: [[start, end], ...]} -> X (D, K, Z, F)."""
    D, K, Z = counts.shape
    zones = ["convention_center", "congress_ave", "second_street", "rainey", "east_6th", "other"]
    hour = cfg["crowd"]["start_hour"] + np.arange(K) * cfg["traffic"]["step_min"] / 60
    lc = np.log1p(counts.astype(np.float64))

    def lag(a, l):
        out = np.empty_like(a); out[:, l:] = a[:, :-l] if l else a; out[:, :l] = a[:, :1]
        return out
    X = np.zeros((D, K, Z, 6 + 2 + 4 + 4))
    for z in range(Z):
        X[:, :, z, z] = 1
    X[..., 6] = np.sin(2 * np.pi * hour / 24)[None, :, None]
    X[..., 7] = np.cos(2 * np.pi * hour / 24)[None, :, None]
    for j, l in enumerate((0, 1, 3, 6)):
        X[..., 8 + j] = lag(lc, l)
    for d in range(D):
        for z, name in enumerate(zones):
            ev = np.array(sched[d]["schedule"].get(name, []) if name != "other" else [])
            if len(ev) == 0:
                X[d, :, z, 12:] = [4, 4, 0, 4]
                continue
            s, e = ev[:, 0][None], ev[:, 1][None]
            hh = hour[:, None]
            to_s = np.where(s >= hh, s - hh, np.inf).min(1)
            to_e = np.where(e >= hh, e - hh, np.inf).min(1)
            since = np.where(e <= hh, hh - e, np.inf).min(1)
            inside = ((hh >= s) & (hh <= e)).any(1)
            X[d, :, z, 12] = np.minimum(to_s, 4); X[d, :, z, 13] = np.minimum(to_e, 4)
            X[d, :, z, 14] = inside; X[d, :, z, 15] = np.minimum(since, 4)
    return X


def main():
    cfg = load_config()
    d = np.load(p("04_traffic/days.npz"))
    counts, sets = d["counts"].astype(np.float64), d["sets"]
    sched = json.load(open(p("04_traffic/schedules.json")))
    X = features(cfg, counts, sched)
    D, K, Z, F = X.shape
    Y = np.empty((D, K, Z)); Y[:, :K - H] = np.log1p(counts[:, H:]); Y[:, K - H:] = np.log1p(counts[:, -1:])
    tr = sets == "train"
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=cfg["seed"])
    m.fit(X[tr].reshape(-1, F), Y[tr].reshape(-1))
    fc = np.expm1(m.predict(X.reshape(-1, F)).reshape(D, K, Z)).clip(0)
    res = {}
    for s in np.unique(sets):
        sel = sets == s
        y = counts[sel][:, H:]; f = fc[sel][:, :-H]; per = counts[sel][:, :-H]
        busy = y.sum(-1) > np.percentile(y.sum(-1), 75)
        res[str(s)] = {"mae_ai": float(np.abs(f - y).mean()), "mae_persistence": float(np.abs(per - y).mean()),
                       "mae_ai_busiest_quarter": float(np.abs(f - y)[busy].mean()),
                       "mae_persistence_busiest_quarter": float(np.abs(per - y)[busy].mean())}
        print(f"{s:9s} MAE per zone, 15 min ahead: AI {res[str(s)]['mae_ai']:.1f} vs persistence "
              f"{res[str(s)]['mae_persistence']:.1f} users (busiest quarter: {res[str(s)]['mae_ai_busiest_quarter']:.1f}"
              f" vs {res[str(s)]['mae_persistence_busiest_quarter']:.1f})")
    np.savez_compressed(p("07_agents/forecast.npz"), fc=fc.astype(np.float32))
    save_json(res, "07_agents/forecast_results.json")


if __name__ == "__main__":
    main()
