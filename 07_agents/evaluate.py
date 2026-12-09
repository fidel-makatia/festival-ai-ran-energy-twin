"""Evaluate every controller on days it never saw. Writes 07_agents/results.json and 07_agents/timeseries.npz.

Scenarios: test (6 festival days), weekday (2, no events), surprise (2, unannounced pop-up show), big (2, crowds
1.5x training), site_down (the 6 test days with the convention-centre macro site off).
Metrics per day: energy (kWh, % saved vs always-on on the same day; total RAN and small-cell layer), share of
user-steps below QoS, worst 5-min step, the show-end surge window (East 6th headliner end -10 / +40 min),
sleep/wake switches, small cells active at 08:00 and 23:30.

Run:  python 07_agents/evaluate.py [--quick]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "06_env")); sys.path.insert(0, str(ROOT / "07_agents"))
from common.cfg import p, save_json  # noqa: E402
from controllers import AlwaysOn, Oracle, PPOController, Predictive, Schedule, Threshold  # noqa: E402
from env import Sim, run_day  # noqa: E402
from physics import ACTIVE  # noqa: E402

QUICK = "--quick" in sys.argv


def step_of(sim, hour):
    return int(round((hour - sim.cfg["crowd"]["start_hour"]) * 60 / sim.cfg["traffic"]["step_min"]))


def summarise(sim, log, ref, d):
    E = np.array([l["e_macro"] + l["e_small"] for l in log]); Es = np.array([l["e_small"] for l in log])
    U = np.array([l["users"] for l in log]); F = np.array([l["fail"] for l in log])
    act = np.array([(l["state"] == ACTIVE).sum() for l in log])
    ev = sim.sched[d]["schedule"].get("east_6th", [])
    out = {"kwh_total": float(E.sum() * sim.net.kwh_per_unit), "kwh_small": float(Es.sum() * sim.net.kwh_per_unit),
           "qos_fail_pct": float(100 * F.sum() / U.sum()), "worst_step_pct": float(100 * (F / np.maximum(U, 1)).max()),
           "switches": int(sum(l["switches"] for l in log)),
           "active_small_0800": int(act[step_of(sim, 8.0)]), "active_small_2330": int(act[step_of(sim, 23.5)])}
    if len(ev) >= 2:
        e = ev[1][1]
        w = slice(max(0, step_of(sim, e - 10 / 60)), step_of(sim, e + 40 / 60) + 1)
        out["surge_fail_pct"] = float(100 * F[w].sum() / max(U[w].sum(), 1))
        out["surge_end_hour"] = float(e)
    if ref is not None:
        out["saved_total_pct"] = float(100 * (1 - out["kwh_total"] / ref["kwh_total"]))
        out["saved_small_pct"] = float(100 * (1 - out["kwh_small"] / ref["kwh_small"]))
    return out, {"E": E, "Es": Es, "U": U, "F": F, "act": act}


def main():
    sim = Sim()
    ctrls = [AlwaysOn(), Threshold(), Schedule(), Predictive(tol=0.001), Predictive(tol=0.003), Predictive(tol=0.01),
             Predictive(tol=0.003, guard=False)]
    for c, t in zip(ctrls[3:], ("0.1", "0.3", "1.0", "0.3_noguard")):
        c.name = f"predictive_ai_tol{t}"
    from stable_baselines3 import PPO
    for name, tilt in (("ppo", True), ("ppo_notilt", False)):
        if p(f"07_agents/{name}.zip").exists():
            c = PPOController(PPO.load(p(f"07_agents/{name}.zip"), device="cpu"), control_tilt=tilt)
            c.name = name
            ctrls.append(c)
    ctrls.append(Oracle())
    sets = sim.days.sets
    scen = {s: list(np.nonzero(sets == s)[0]) for s in ("test", "weekday", "surprise", "big")}
    scen["site_down"] = scen["test"]
    if QUICK:
        scen = {k: v[:1] for k, v in scen.items()}
    res, ts = {}, {}
    t0 = time.time()
    for sname, days in scen.items():
        kw_base = {"site_down": 1} if sname == "site_down" else {}
        res[sname] = {}
        for d in days:
            ref = None
            for c in ctrls:
                kw = dict(kw_base)
                if c.name == "oracle":
                    kw["wake_steps"] = 0
                log = run_day(sim, c, int(d), **kw)
                s, series = summarise(sim, log, ref, int(d))
                if c.name == "always_on":
                    ref = s
                res[sname].setdefault(c.name, []).append(s)
                if sname == "test" and d == days[0]:
                    ts[c.name] = series
            print(f"  {sname} day {d} done, {time.time() - t0:.0f} s", flush=True)
    agg = {}
    for sname, r in res.items():
        agg[sname] = {}
        for cname, lst in r.items():
            agg[sname][cname] = {k: float(np.mean([x[k] for x in lst])) for k in lst[0] if isinstance(lst[0][k], (int, float))}
    save_json({"per_day": res, "mean": agg, "controllers": [c.name for c in ctrls],
               "days": {k: [int(x) for x in v] for k, v in scen.items()}}, "07_agents/results.json")
    np.savez_compressed(p("07_agents/timeseries.npz"), **{f"{c}__{k}": v for c, s in ts.items() for k, v in s.items()},
                        day=int(scen["test"][0]))
    for sname, r in agg.items():
        print(f"\n== {sname}")
        for cname, m in r.items():
            print(f"  {cname:22s} saved total {m.get('saved_total_pct', 0):5.1f}%  small {m.get('saved_small_pct', 0):5.1f}% | "
                  f"QoS fail {m['qos_fail_pct']:5.2f}%  worst {m['worst_step_pct']:5.1f}%  surge {m.get('surge_fail_pct', float('nan')):5.2f}% | "
                  f"switches {m['switches']:.0f}")


if __name__ == "__main__":
    main()
