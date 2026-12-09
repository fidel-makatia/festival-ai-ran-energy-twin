"""Synthetic SXSW-style crowds and demand. SYNTHETIC: no event, operator or phone data of any kind was used.

One day = 06:00-03:00 in 5-min steps (252). People outdoors per zone come from a published schedule template with
random variation per day:
  convention_center  daytime sessions, lunch break, afternoon exit
  congress_ave       daytime street activity, early-evening free show
  second_street      evening restaurants / bars
  rainey             afternoon-to-late bar crowd
  east_6th           night showcases; the headliner's end at ~00:00 is the big exodus
Crowds build up before a start (logistic ramp), plateau with noise, and leave after an end; leaving people spill into
the surrounding streets for ~30 min (the show-end surge). Background: residents / office workers / visitors with a
daily profile. Active users = people x active fraction; some active users upload live video (UL-heavy).

Day sets (seeds differ, so test days have schedules the controllers never saw):
  train (24), test (6) festival days; weekday (2) with no events (ordinary-day control);
  surprise (2): festival day + an unannounced pop-up show (not in the published schedule);
  big (2): festival day with crowds 1.5x larger than ever seen in training.
Writes 04_traffic/days.npz: per day and step the active users' grid-point indices and uploader flags, per-zone
counts, and the published schedule (what a forecaster may know in advance).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p, save_json  # noqa: E402

ZONES = ["convention_center", "congress_ave", "second_street", "rainey", "east_6th"]
# (start_h, end_h, peak outdoor people) templates; hours past midnight written as 24+
TEMPLATE = {
    "convention_center": [(9.5, 12.0, 2600), (13.3, 18.0, 3000)],
    "congress_ave": [(11.0, 16.5, 1200), (17.5, 19.5, 2600)],
    "second_street": [(18.0, 23.5, 1500)],
    "rainey": [(15.5, 21.0, 1800), (21.0, 26.0, 3200)],
    "east_6th": [(19.5, 22.5, 3500), (22.5, 24.0, 6500), (24.3, 26.0, 3000)],
}
POPUP = [(56, 200, 60), (459, 227, 60)]        # Brush Square, Palm Park (x, y, radius): pop-up show locations


def hour_of(cfg, k):
    return cfg["crowd"]["start_hour"] + k * cfg["traffic"]["step_min"] / 60


def logistic(x):
    return 1 / (1 + np.exp(-x))


def event_curve(h, start, end, peak, ramp_in, ramp_out):
    """People present: logistic rise over ramp_in before start, fall over ramp_out after end."""
    return peak * logistic((h - start + ramp_in / 2) / (ramp_in / 6)) * logistic((end + ramp_out / 2 - h) / (ramp_out / 6))


def background_profile(h, festival):
    """Outdoor background people (fraction of the base density) over the day."""
    hh = h % 24
    base = 0.25 + 0.55 * np.exp(-((hh - 8.5) / 1.2) ** 2) + 0.75 * np.exp(-((hh - 12.5) / 1.5) ** 2) \
        + 0.6 * np.exp(-((hh - 17.5) / 1.3) ** 2) + 0.35 * np.exp(-((hh - 21) / 2.0) ** 2)
    base = np.where((hh < 6) | (h >= 24), 0.12, base)
    return base * (1.6 if festival else 1.0)


def street_points(cfg):
    """Street-level points that some cell can be heard at (SNR >= coverage threshold with every cell on)."""
    g = np.load(p("03_raytrace/pathgain.npz"))
    nc = cfg["network"]
    best = np.maximum(nc["macro"]["tx_power_dbm"] + g["macro"].astype(np.float32).max((0, 1)),
                      nc["small"]["tx_power_dbm"] + g["small"].astype(np.float32).max(0))
    noise = -174 + 10 * np.log10(nc["band"]["bandwidth_hz"]) + nc["band"]["noise_figure_db"]
    ys, xs = np.nonzero(g["street"] & (best - noise >= cfg["qos"]["coverage_sinr_db"]))
    flat = ys * len(g["xs"]) + xs
    return flat.astype(np.int32), g["xs"][xs], g["ys"][ys]


def zone_weights(px, py, cx, cy, r, spill=False):
    d = np.hypot(px - cx, py - cy)
    if spill:     # leaving crowd: ring around the venue out to ~3 r
        w = np.exp(-((d - 1.6 * r) / (0.9 * r)) ** 2) * (d < 3.2 * r)
    else:
        w = np.exp(-0.5 * (d / (0.55 * r)) ** 2) * (d < 1.5 * r)
    return w / max(w.sum(), 1e-12)


def make_day(cfg, kind, seed, pts):
    rng = np.random.default_rng(seed)
    flat, px, py = pts
    K = cfg["crowd"]["steps"]
    h = np.array([hour_of(cfg, k) for k in range(K)])
    area_km2 = (2 * cfg["area"]["half_size_m"] / 1000) ** 2
    festival = kind != "weekday"
    scale = rng.uniform(0.75, 1.2) * (1.5 if kind == "big" else 1.0)
    hs = cfg["traffic"]["hotspots"]
    people = {z: np.zeros(K) for z in ZONES}
    spill = {z: np.zeros(K) for z in ZONES}
    schedule = {z: [] for z in ZONES}
    for z in ZONES:
        evs = TEMPLATE[z] if festival else ([(21.0, 25.0, 700)] if z == "east_6th" else
                                            [(11.5, 13.5, 250)] if z == "congress_ave" else [])
        for (s0, e0, pk) in evs:
            s = s0 + rng.normal(0, 0.4); e = max(s + 0.75, e0 + rng.normal(0, 0.4))
            pk = pk * scale * rng.uniform(0.7, 1.3) * (1 if festival else 1.0)
            people[z] += event_curve(h, s, e, pk, rng.uniform(0.6, 1.3), rng.uniform(0.3, 0.6))
            # leaving crowd spills into surrounding streets for ~30 min after the end
            spill[z] += 0.7 * pk * np.exp(-0.5 * ((h - e - 0.25) / 0.2) ** 2)
            schedule[z].append([float(s), float(e)])
        people[z] *= np.exp(rng.normal(0, 0.06, K))                               # minute-to-minute noise
    popup = np.zeros(K); popup_xy = None
    if kind == "surprise":
        x, y, r = POPUP[seed % 2]
        s = rng.uniform(17.0, 21.0)
        popup = event_curve(h, s, s + 1.5, 2500 * scale, 0.5, 0.3)
        popup_xy = (x, y, r)
    bg = cfg["traffic"]["base_users_per_km2"] * area_km2 * background_profile(h, festival)
    cr = cfg["crowd"]
    users, upl, counts, zlab = [], [], [], []
    for k in range(K):
        idx, up, cnt, zl = [], [], [], []
        n_bg = rng.poisson(bg[k] * cr["active_background"])
        idx.append(rng.integers(0, len(flat), n_bg)); up.append(rng.random(n_bg) < cr["uploader_background"])
        zl.append(np.full(n_bg, len(ZONES)))
        for z in ZONES:
            (cx, cy), r = hs[z]
            n = rng.poisson(people[z][k] * cr["active_event"])
            ns = rng.poisson(spill[z][k] * cr["active_event"])
            idx.append(rng.choice(len(flat), n, p=zone_weights(px, py, cx, cy, r)))
            idx.append(rng.choice(len(flat), ns, p=zone_weights(px, py, cx, cy, r, spill=True)))
            up.append(rng.random(n + ns) < cr["uploader_event"])
            zl.append(np.full(n + ns, ZONES.index(z)))
            cnt.append(n + ns)
        n_pop = rng.poisson(popup[k] * cr["active_event"])
        if n_pop:
            x, y, r = popup_xy
            idx.append(rng.choice(len(flat), n_pop, p=zone_weights(px, py, x, y, r)))
            up.append(rng.random(n_pop) < cr["uploader_event"])
            zl.append(np.full(n_pop, len(ZONES)))
        cnt.append(n_bg + n_pop)                       # "other": background + pop-up (not a scheduled zone)
        users.append(np.concatenate(idx).astype(np.int32)); upl.append(np.concatenate(up))
        zlab.append(np.concatenate(zl).astype(np.int8))
        counts.append(cnt)
    return {"users": users, "upl": upl, "zone": zlab, "counts": np.array(counts, np.int32), "schedule": schedule,
            "kind": kind, "seed": seed, "scale": float(scale), "popup": popup_xy}


def main():
    cfg = load_config()
    pts = street_points(cfg)
    days, base = [], cfg["seed"] * 1000
    for kind, n in cfg["crowd"]["days"].items():
        for i in range(n):
            seed = base + {"train": 0, "test": 100, "weekday": 200, "surprise": 300, "big": 400}[kind] + i
            days.append(make_day(cfg, "festival" if kind in ("train", "test") else kind, seed, pts))
            days[-1]["set"] = kind
    # flatten into arrays: per (day, step) offsets into one big user list
    U = np.concatenate([u for d in days for u in d["users"]])
    UP = np.concatenate([u for d in days for u in d["upl"]])
    ZL = np.concatenate([u for d in days for u in d["zone"]])
    lens = np.array([[len(u) for u in d["users"]] for d in days])
    np.savez_compressed(p("04_traffic/days.npz"), users=U, upl=UP, zone=ZL, lens=lens,
                        counts=np.stack([d["counts"] for d in days]), point_flat=pts[0],
                        sets=np.array([d["set"] for d in days]), zones=np.array(ZONES + ["other"]))
    save_json([{"set": d["set"], "kind": d["kind"], "seed": d["seed"], "scale": d["scale"], "schedule": d["schedule"],
                "popup": d["popup"]} for d in days], "04_traffic/schedules.json")
    tot = lens.sum(1)
    print(f"{len(days)} days, {len(U)} user-steps; active users per step: median {np.median(lens):.0f}, "
          f"max {lens.max()}; per-day max by set: " +
          ", ".join(f"{s} {lens[[d['set'] == s for d in days]].max()}" for s in cfg["crowd"]["days"]))
    i = 0
    k_mid = int((24 - cfg["crowd"]["start_hour"]) * 60 / cfg["traffic"]["step_min"])
    print("train day 0 active users at 08:00 / 13:00 / 00:15:", lens[i, 24], lens[i, 84], lens[i, k_mid + 3])


if __name__ == "__main__":
    main()
