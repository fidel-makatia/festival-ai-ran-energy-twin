"""Data for the P2 explainer video: one held-out festival day, Predictive AI vs always on (simulation).

Writes 10_video/video_data.json (cells, sites, per-step states / users / energy / QoS, in the P1 render frame)
and 10_video/crowd/####.png (crowd-density overlay, one per video frame of the time-lapse).
Timeline (30 fps): 1-120 title flyover (06:00), 121-1200 time-lapse 06:00-03:00, 1201-1350 results card.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "06_env")); sys.path.insert(0, str(ROOT / "07_agents"))
from controllers import AlwaysOn, Predictive  # noqa: E402
from env import Sim, run_day  # noqa: E402

HERE = Path(__file__).resolve().parent
OFF = (338.18, -129.27)                   # P2 scene origin in the P1 render frame (same UTM zone, metres)
T0, T1, N = 121, 1200, 1350
RES, HALF = 384, 540.0


def main():
    sim = Sim()
    d = int(np.nonzero(sim.days.sets == "test")[0][0])
    logs = {c.name: run_day(sim, c, d) for c in (AlwaysOn(), Predictive())}
    ai, ao = logs["predictive_ai"], logs["always_on"]
    K = len(ai)
    es_ai = np.cumsum([l["e_small"] for l in ai]); es_ao = np.cumsum([l["e_small"] for l in ao])
    net = json.load(open(ROOT / "02_network/network.json"))
    out = {"offset": OFF, "day": d, "T0": T0, "T1": T1, "N": N, "K": K,
           "hours": [6 + k * 5 / 60 for k in range(K)],
           "state": [l["state"].tolist() for l in ai],
           "users": [float(l["users"]) for l in ai],
           "fail_ai": [float(l["fail"] / max(l["users"], 1)) for l in ai],
           "fail_ao": [float(l["fail"] / max(l["users"], 1)) for l in ao],
           "saved_small_pct": [float(100 * (1 - a / b)) for a, b in zip(es_ai, es_ao)],
           "cells": [{"x": c["x"] + OFF[0], "y": c["y"] + OFF[1], "z": c["z"], "zone": c["hotspot"]} for c in net["small"]],
           "sites": [{"x": s["x"] + OFF[0], "y": s["y"] + OFF[1], "z": s["z"], "roof": s["roof_m"]} for s in net["sites"]],
           "crowd_half": HALF, "crowd_center": OFF}
    U = sum(l["users"] for l in ai); out["summary"] = {
        "saved_small_pct": out["saved_small_pct"][-1],
        "fail_ai_pct": 100 * sum(l["fail"] for l in ai) / U, "fail_ao_pct": 100 * sum(l["fail"] for l in ao) / U}
    json.dump(out, open(HERE / "video_data.json", "w"))
    # crowd density per step, then interpolated per video frame
    xy = sim.net.xy
    ij = np.clip(((xy + HALF) / (2 * HALF) * RES).astype(int), 0, RES - 1)
    dens = np.zeros((K, RES, RES), np.float32)
    for k in range(K):
        pts, a, b = sim.users(d, k)
        np.add.at(dens[k], (ij[pts, 1], ij[pts, 0]), a + b)
        dens[k] = gaussian_filter(dens[k], 2.2)
    dens /= np.percentile(dens[dens > 0], 99.5)
    (HERE / "crowd").mkdir(exist_ok=True)
    for f in range(1, N + 1):
        s = np.clip((f - T0) / (T1 - T0) * (K - 1), 0, K - 1)
        k0 = int(s); k1 = min(k0 + 1, K - 1); w = s - k0
        v = np.clip((1 - w) * dens[k0] + w * dens[k1], 0, 1)[::-1]          # image row 0 = north
        rgba = np.zeros((RES, RES, 4), np.uint8)
        rgba[..., 0] = 255; rgba[..., 1] = (120 + 120 * v).astype(np.uint8); rgba[..., 2] = (40 * v).astype(np.uint8)
        rgba[..., 3] = (255 * np.sqrt(v)).astype(np.uint8)
        Image.fromarray(rgba).save(HERE / "crowd" / f"{f:04d}.png")
    print("day", d, out["summary"])


if __name__ == "__main__":
    main()
