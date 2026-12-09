"""Day simulator + gymnasium environment (the fast surrogate).

Control every 5 min. Decisions at step k use what is known at the start of k: the previous step's measured loads,
users and failures per cell, the zone counts up to k-1, the published schedule and the 15-min forecast made at k-1.
Small cells: target state per cell in {on, light sleep, deep sleep}. Light sleep wakes within the step; deep
sleep needs `deep_wake_steps` steps (10 min) during which the cell draws idle power but serves nobody.
Macro sectors: tilt per sector from the tilt set. Optional site outage (stress test).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "06_env")); sys.path.insert(0, str(ROOT / "07_agents"))
from common.cfg import load_config, p  # noqa: E402
from physics import ACTIVE, DEEP, LIGHT, WAKING, Days, Net  # noqa: E402

ON, LIGHT_T, DEEP_T = 0, 1, 2
DEEP_WAKE_STEPS = 2


class Sim:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.net, self.days = Net(self.cfg), Days()
        self.fc = np.load(p("07_agents/forecast.npz"))["fc"]                        # (D, K, Z) count at k+3
        self.sched = json.load(open(p("04_traffic/schedules.json")))
        from forecast import features
        self.sfeat = features(self.cfg, self.days.counts.astype(float), self.sched)[..., 12:15]   # (D, K, Z, 3)
        self.K, self.Z = self.days.K, self.days.counts.shape[2]
        self.n_s, self.n_m, self.n_t = self.net.n_s, self.net.n_m, self.net.n_t
        net_json = json.load(open(p("02_network/network.json")))
        self.small_zone = np.array([["convention_center", "congress_ave", "second_street", "rainey",
                                     "east_6th"].index(c["hotspot"]) for c in net_json["small"]])
        self.sector_site = np.array([m["site"] for m in net_json["macro"]])
        self.cache = {}
        self.e_ref = None

    def users(self, d, k, scale=None):
        """Aggregated users of (day, step); cached (unscaled: for good; scaled: for the current episode)."""
        key = (d, k, None if scale is None else id(scale))
        if key in self.cache:
            return self.cache[key]
        out = self.days.step(d, k, scale)
        if scale is not None and len(self.cache) > 40000:
            self.cache = {kk: v for kk, v in self.cache.items() if kk[2] is None}
        self.cache[key] = out
        return out

    # ----------------------------------------------------------------- one day
    def reset(self, d, zone_scale=None, site_down=None, wake_steps=DEEP_WAKE_STEPS):
        self.d, self.k = d, 0
        self.scale = zone_scale
        self.wake_steps = wake_steps
        self.state = np.full(self.n_s, ACTIVE)
        self.timer = np.zeros(self.n_s, int)
        self.tilt = np.full(self.n_m, self.net.default_tilt)
        self.macro_up = np.ones(self.n_m, bool)
        if site_down is not None:
            self.macro_up[self.sector_site == site_down] = False
        self.last = None
        self.log = []
        return self.observe()

    def observe(self):
        d, k = self.d, self.k
        km = max(k - 1, 0)
        cnt = self.days.counts[d, km].astype(float)
        if self.scale is not None:
            cnt = cnt * self.scale
        fc = self.fc[d, km] * (1 if self.scale is None else self.scale)
        L = self.last
        nm = self.n_m
        return {"k": k, "hour": self.cfg["crowd"]["start_hour"] + k * self.cfg["traffic"]["step_min"] / 60,
                "counts": cnt, "forecast": fc, "sched": self.sfeat[d, min(k, self.K - 1)], "state": self.state.copy(),
                "timer": self.timer.copy(), "tilt": self.tilt.copy(),
                "rho_s": L["rho"][nm:] if L else np.zeros(self.n_s), "rho_m": L["rho"][:nm] if L else np.zeros(nm),
                "users_s": L["users_c"][nm:] if L else np.zeros(self.n_s),
                "fail_s": L["fail_c"][nm:] if L else np.zeros(self.n_s),
                "fail_frac": (L["fail"] / max(L["users"], 1)) if L else 0.0, "users": L["users"] if L else 0.0}

    def apply(self, target, tilt):
        """target (n_s,) in {ON, LIGHT_T, DEEP_T}; tilt (n_m,) tilt indices. Returns number of state switches."""
        sw = 0
        for c in range(self.n_s):
            s, t = self.state[c], target[c]
            if s == WAKING:
                if t == DEEP_T:
                    self.state[c] = DEEP; self.timer[c] = 0; sw += 1
                continue
            if t == ON and s == LIGHT:
                self.state[c] = ACTIVE; sw += 1
            elif t == ON and s == DEEP:
                if self.wake_steps == 0:
                    self.state[c] = ACTIVE
                else:
                    self.state[c] = WAKING; self.timer[c] = self.wake_steps
                sw += 1
            elif t == LIGHT_T and s in (ACTIVE, DEEP):
                self.state[c] = LIGHT; sw += 1
            elif t == DEEP_T and s in (ACTIVE, LIGHT):
                self.state[c] = DEEP; sw += 1
        self.tilt = np.asarray(tilt, int)
        return sw

    def step(self, target, tilt):
        sw = self.apply(target, tilt)
        pts, a, b = self.users(self.d, self.k, self.scale)
        r = self.net.step(pts, a, b, self.tilt, self.state, self.macro_up)
        r["switches"] = sw
        r["state"] = self.state.copy()
        r["tilt"] = self.tilt.copy()
        self.log.append({key: r[key] for key in ("users", "fail", "fail_dl", "fail_ul", "e_macro", "e_small",
                                                 "switches")} | {"state": r["state"], "tilt": r["tilt"],
                                                                  "rho": r["rho"]})
        # waking cells count down; they serve from the step after the countdown ends
        w = self.state == WAKING
        self.timer[w] -= 1
        done_w = w & (self.timer <= 0)
        self.state[done_w] = ACTIVE
        self.last = r
        self.k += 1
        return r, self.k >= self.K


def run_day(sim, controller, d, **kw):
    obs = sim.reset(d, **kw)
    controller.reset(sim)
    done = False
    while not done:
        target, tilt = controller.act(obs)
        _, done = sim.step(target, tilt)
        obs = sim.observe()
    return sim.log


# --------------------------------------------------------------------- gymnasium wrapper for PPO
def obs_vector(o, sim):
    h = o["hour"]
    st = np.eye(4)[o["state"]].ravel()
    return np.concatenate([[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)],
                           np.log1p(o["counts"]) / 7, np.log1p(o["forecast"]) / 7, o["sched"].ravel() / 4,
                           st, o["timer"] / DEEP_WAKE_STEPS, o["rho_s"], np.log1p(o["users_s"]) / 6,
                           np.log1p(o["fail_s"]) / 4, o["tilt"] / (sim.n_t - 1), o["rho_m"],
                           [o["fail_frac"] * 10, np.log1p(o["users"]) / 8]]).astype(np.float32)


class RanEnv(gym.Env):
    """Reward per step = -(energy / E_ref) - lam * (share of users below QoS) - mu * switches."""

    def __init__(self, sim=None, days=None, lam=40.0, mu=0.002, control_tilt=True, augment=True, seed=0):
        self.sim = sim or Sim()
        self.days_ = days if days is not None else np.nonzero(self.sim.days.sets == "train")[0]
        self.lam, self.mu, self.control_tilt, self.augment = lam, mu, control_tilt, augment
        self.rng = np.random.default_rng(seed)
        n_s, n_m, n_t = self.sim.n_s, self.sim.n_m, self.sim.n_t
        self.action_space = gym.spaces.MultiDiscrete([3] * n_s + ([n_t] * n_m if control_tilt else []))
        o = self.sim.reset(self.days_[0])
        self.observation_space = gym.spaces.Box(-5, 5, (len(obs_vector(o, self.sim)),), np.float32)
        self.e_ref = 80.0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        d = int(self.rng.choice(self.days_))
        scale = self.rng.uniform(0.85, 1.25, self.sim.Z) if self.augment else None
        self.o = self.sim.reset(d, zone_scale=scale)
        return obs_vector(self.o, self.sim), {}

    def step(self, action):
        n_s = self.sim.n_s
        target = np.asarray(action[:n_s])
        tilt = np.asarray(action[n_s:]) if self.control_tilt else np.full(self.sim.n_m, self.sim.net.default_tilt)
        r, done = self.sim.step(target, tilt)
        frac = r["fail"] / max(r["users"], 1)
        rew = -(r["e_macro"] + r["e_small"]) / self.e_ref - self.lam * frac - self.mu * r["switches"]
        self.o = self.sim.observe()
        return obs_vector(self.o, self.sim), float(rew), done, False, {"fail_frac": frac}
