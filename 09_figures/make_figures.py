"""Figures from 07_agents/results.json, timeseries.npz, forecast_results.json. All from the simulation."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p  # noqa: E402
from common.plotstyle import ACCENT, DARK, GREY, LIGHT, caption, style  # noqa: E402

OUT = ROOT / "09_figures"
NICE = {"always_on": "Always on", "threshold": "Load threshold", "schedule": "Event schedule",
        "predictive_ai_tol0.1": "Predictive AI (strict)", "predictive_ai_tol0.3": "Predictive AI",
        "predictive_ai_tol1.0": "Predictive AI (loose)", "predictive_ai_tol0.3_noguard": "Predictive AI, no coverage guard", "ppo": "PPO (RL)", "ppo_notilt": "PPO, no tilt",
        "oracle": "Oracle (not causal)"}
MAIN = "predictive_ai_tol0.3"


def col(c):
    return ACCENT if c == MAIN else (DARK if c in ("ppo", "oracle") else GREY)


def fig_tradeoff(R):
    m = R["mean"]["test"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for c, v in m.items():
        x, y = v.get("saved_small_pct", 0.0), v["qos_fail_pct"]
        ax.scatter(x, y, s=90 if c == MAIN else 55, color=col(c), zorder=3,
                   marker="*" if c == "oracle" else "o")
        off, ha = {MAIN: ((10, -3), "left"), "predictive_ai_tol0.1": ((9, -3), "left"),
                   "oracle": ((0, -15), "center"), "predictive_ai_tol0.3_noguard": ((-8, 7), "right")
                   }.get(c, ((6, 4), "left"))
        ax.annotate(NICE.get(c, c), (x, y), xytext=off, textcoords="offset points", fontsize=9, ha=ha, fontweight="bold" if c == MAIN else "normal",
                    color=col(c) if c == MAIN else DARK)
    ax.set_xlabel("Small-cell energy saved vs always on (%)")
    ax.set_ylabel("User-steps below QoS (%)")
    ax.set_title("Energy vs service on 6 held-out festival days")
    caption(fig, "Simulation: Sionna RT path gains + analytic load/SINR surrogate, synthetic crowds. "
                 "Oracle knows the current crowd and wakes instantly, so it is a bound, not a controller.")
    fig.savefig(OUT / "tradeoff.png", dpi=160); fig.savefig(OUT / "tradeoff.svg"); plt.close(fig)


def fig_day(R, cfg):
    t = np.load(p("07_agents/timeseries.npz"))
    K = len(t["always_on__U"])
    h = cfg["crowd"]["start_hour"] + np.arange(K) * cfg["traffic"]["step_min"] / 60
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1]})
    ax[0].fill_between(h, t["always_on__U"], color=LIGHT); ax[0].plot(h, t["always_on__U"], color=DARK, lw=1.2)
    ax[0].set_ylabel("Active users")
    show = [c for c in ("always_on", "threshold", MAIN, "ppo") if f"{c}__act" in t.files]
    for c in show:
        ax[1].step(h, t[f"{c}__act"], where="post", color=col(c) if c != "always_on" else DARK,
                   lw=2.2 if c == MAIN else 1.3, label=NICE[c], ls="--" if c == "always_on" else "-")
        ax[2].plot(h, 100 * t[f"{c}__F"] / np.maximum(t[f"{c}__U"], 1), color=col(c) if c != "always_on" else DARK,
                   lw=1.8 if c == MAIN else 1.0, label=NICE[c], alpha=0.9)
    ax[1].set_ylabel("Small cells on"); ax[1].set_ylim(-0.5, 19); ax[1].legend(ncol=4, loc="upper left", fontsize=9)
    ax[2].set_ylabel("Users below QoS (%)"); ax[2].set_xlabel("Hour (24+ = after midnight)")
    ax[0].set_title(f"One held-out festival day (day {int(t['day'])})")
    caption(fig, "Simulation. Users below QoS = no 5 Mbps DL (or 2 Mbps UL for live uploaders) or SINR < -6 dB.")
    fig.savefig(OUT / "day_timeline.png", dpi=160); fig.savefig(OUT / "day_timeline.svg"); plt.close(fig)


def fig_scenarios(R):
    scen = [s for s in ("test", "weekday", "surprise", "big", "site_down") if s in R["mean"]]
    ctr = [c for c in ("threshold", "schedule", MAIN, "ppo", "oracle") if c in R["mean"]["test"]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.8 / len(ctr)
    shade = {"threshold": "#D1D5DB", "schedule": GREY, MAIN: ACCENT, "ppo": "#4B5563", "oracle": DARK}
    for i, c in enumerate(ctr):
        xs = np.arange(len(scen)) + (i - (len(ctr) - 1) / 2) * w
        kw = dict(color=shade[c], zorder=3, edgecolor="white", linewidth=0.6)
        ax[0].bar(xs, [R["mean"][s][c].get("saved_small_pct", 0) for s in scen], w, label=NICE[c], **kw)
        ax[1].bar(xs, [R["mean"][s][c]["qos_fail_pct"] - R["mean"][s]["always_on"]["qos_fail_pct"] for s in scen],
                  w, **kw)
    for a in ax:
        a.set_xticks(np.arange(len(scen)), [s.replace("_", " ") for s in scen])
    ax[0].set_ylabel("Small-cell energy saved (%)"); ax[1].set_ylabel("Extra users below QoS vs always on (pp)")
    ax[1].axhline(0, color=DARK, lw=0.8)
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle("Stress tests on days never used for training (simulation)", y=1.04)
    caption(fig, "Right: below zero = fewer users below QoS than keeping every cell on (fewer active cells also "
                 "means less interference). PPO also steers macro tilt; the others keep the default tilt.", y=-0.04)
    fig.savefig(OUT / "scenarios.png", dpi=160); fig.savefig(OUT / "scenarios.svg"); plt.close(fig)


def fig_forecast():
    f = json.load(open(p("07_agents/forecast_results.json")))
    sets = [s for s in ("test", "surprise", "big", "weekday") if s in f]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(sets))
    ax.bar(x - 0.2, [f[s]["mae_persistence_busiest_quarter"] for s in sets], 0.4, color=GREY, label="Persistence")
    ax.bar(x + 0.2, [f[s]["mae_ai_busiest_quarter"] for s in sets], 0.4, color=ACCENT, label="Gradient-boosted forecast")
    ax.set_xticks(x, sets); ax.set_ylabel("MAE, users per zone")
    ax.set_title("15-min-ahead crowd forecast, busiest quarter of steps"); ax.legend()
    fig.savefig(OUT / "forecast.png", dpi=160); fig.savefig(OUT / "forecast.svg"); plt.close(fig)


def run_states(R):
    """Replay the Predictive AI and the threshold rule on the timeline day to get per-cell states."""
    sys.path.insert(0, str(ROOT / "06_env")); sys.path.insert(0, str(ROOT / "07_agents"))
    from controllers import Predictive, Threshold
    from env import Sim, run_day
    sim = Sim()
    d = int(np.load(p("07_agents/timeseries.npz"))["day"])
    out = {}
    for c in (Predictive(), Threshold()):
        log = run_day(sim, c, d)
        out[c.name] = {"state": np.array([l["state"] for l in log]), "U": np.array([l["users"] for l in log]),
                       "F": np.array([l["fail"] for l in log])}
    return sim, d, out


def fig_map(sim, d, st, cfg):
    from physics import ACTIVE
    net = json.load(open(p("02_network/network.json")))
    k0 = lambda h: int(round((h - cfg["crowd"]["start_hour"]) * 60 / cfg["traffic"]["step_min"]))
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax, (h, lab) in zip(axs, ((8.0, "08:00"), (23.5, "23:30"))):
        k = k0(h)
        pts, a, b = sim.users(d, k)
        ax.scatter(sim.net.xy[:, 0], sim.net.xy[:, 1], s=0.6, color=LIGHT, zorder=1)
        ax.scatter(sim.net.xy[pts, 0], sim.net.xy[pts, 1], s=2 + 3 * np.sqrt(a + b), color=GREY, alpha=0.5,
                   lw=0, zorder=2)
        for site in net["sites"]:
            ax.scatter(site["x"], site["y"], marker="^", s=110, color=DARK, zorder=4)
        state = st["predictive_ai"]["state"][k]
        on = state == ACTIVE
        sx = np.array([c["x"] for c in net["small"]]); sy = np.array([c["y"] for c in net["small"]])
        ax.scatter(sx[on], sy[on], s=90, color=ACCENT, edgecolor="white", zorder=5)
        ax.scatter(sx[~on], sy[~on], s=90, facecolor="white", edgecolor=DARK, lw=1.2, zorder=5)
        ax.set_title(f"{lab}: {on.sum()} of {len(on)} small cells on, {int(a.sum() + b.sum())} active users")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="^", ls="", color=DARK, ms=9, label="Macro site (3 sectors)"),
         Line2D([], [], marker="o", ls="", color=ACCENT, ms=9, label="Small cell on"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=DARK, ms=9, label="Small cell asleep"),
         Line2D([], [], marker="o", ls="", color=GREY, alpha=0.6, ms=6, label="Active users (synthetic)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Downtown Austin twin, predictive AI controller, held-out festival day {d}")
    caption(fig, "Simulation, synthetic crowd. Streets and buildings: OpenStreetMap / City of Austin open data. "
                 "Channels: Sionna RT. No operator data.", y=-0.06)
    fig.savefig(OUT / "map_0800_2330.png", dpi=160); fig.savefig(OUT / "map_0800_2330.svg"); plt.close(fig)


def fig_surge(sim, d, st, cfg):
    ev = sim.sched[d]["schedule"].get("east_6th", [])
    end = ev[1][1]
    h = cfg["crowd"]["start_hour"] + np.arange(sim.K) * cfg["traffic"]["step_min"] / 60
    w = (h >= end - 0.5) & (h <= end + 0.75)
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    m = (h[w] - end) * 60
    for name, lab, c in (("threshold", "Load threshold (reactive)", GREY), ("predictive_ai", "Predictive AI", ACCENT)):
        s = st[name]
        ax[0].step(m, (s["state"][w] == 0).sum(1), where="post", color=c, lw=2, label=lab)
        ax[1].plot(m, 100 * s["F"][w] / np.maximum(s["U"][w], 1), color=c, lw=2, label=lab)
    ax[0].set_ylabel("Small cells on"); ax[0].legend()
    ax[1].set_ylabel("Users below QoS (%)"); ax[1].set_xlabel("Minutes from the East 6th headliner's scheduled end")
    for a in ax:
        a.axvline(0, color=DARK, lw=0.8, ls="--")
    ax[0].set_title("Show-end surge, held-out festival day (simulation)")
    fig.savefig(OUT / "surge_zoom.png", dpi=160); fig.savefig(OUT / "surge_zoom.svg"); plt.close(fig)


def main():
    style()
    cfg = load_config()
    R = json.load(open(p("07_agents/results.json")))
    fig_tradeoff(R); fig_day(R, cfg); fig_scenarios(R); fig_forecast()
    sim, d, st = run_states(R)
    fig_map(sim, d, st, cfg); fig_surge(sim, d, st, cfg)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
