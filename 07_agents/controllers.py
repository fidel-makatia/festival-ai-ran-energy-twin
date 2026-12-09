"""Controllers. Each has reset(sim) and act(obs) -> (small-cell targets, macro tilt indices).

  AlwaysOn       every small cell on, default tilt (energy upper bound, best QoS)
  Threshold      deep-sleep a small cell after its load stays < 5 % for 15 min; wake it when the macro sector
                 covering it exceeds 50 % load (reactive; the 10-min deep-sleep wake-up delay hurts at surges)
  Schedule       zone cells on from 60 min before a scheduled start to 45 min after a scheduled end, else deep sleep
  Oracle         per step, knows the CURRENT users exactly and wakes instantly (run with wake_steps=0):
                 greedy minimum set of small cells that keeps QoS within tolerance. Not causal; an upper bound.
  Predictive AI  forecast (gradient-boosted trees, 15 min ahead) -> predicted crowd at k+2 -> same greedy search;
                 cells needed now or at k+2 stay on / start waking now; cells needed in neither sleep (light sleep
                 if their zone has a scheduled start or end within 30 min, else deep). Coverage guard: a cell
                 that is the only coverage of some streets never deep-sleeps (users appear there unannounced)
  PPO            reinforcement-learning policy (07_agents/train_ppo.py), wraps a trained SB3 model
"""
from __future__ import annotations

import numpy as np

from env import DEEP_T, LIGHT_T, ON, obs_vector
from physics import ACTIVE, DEEP, WAKING
from physics import LIGHT as LIGHT_S

TOL = 0.003          # greedy: small cells may sleep while total failures stay within 0.3 % of users of all-on


class AlwaysOn:
    name = "always_on"

    def reset(self, sim):
        self.sim = sim

    def act(self, o):
        return np.full(self.sim.n_s, ON), np.full(self.sim.n_m, self.sim.net.default_tilt)


class Threshold:
    name = "threshold"

    def __init__(self, low=0.05, hold=3, wake=0.5):
        self.low, self.hold, self.wake = low, hold, wake

    def reset(self, sim):
        self.sim = sim
        net = sim.net
        # macro sector covering each small cell: strongest macro at the street point nearest the cell
        import json
        from common.cfg import p
        cells = json.load(open(p("02_network/network.json")))["small"]
        idx = [int(np.argmin(np.hypot(net.xy[:, 0] - c["x"], net.xy[:, 1] - c["y"]))) for c in cells]
        self.cover = net.pg_m[:, net.default_tilt, idx].argmax(0)
        self.quiet = np.zeros(sim.n_s, int)
        self.target = np.full(sim.n_s, ON)

    def act(self, o):
        on = o["state"] == ACTIVE
        self.quiet = np.where(on & (o["rho_s"] < self.low), self.quiet + 1, 0)
        sleep = on & (self.quiet >= self.hold)
        wake = (o["state"] != ACTIVE) & (o["rho_m"][self.cover] > self.wake)
        self.target = np.where(sleep, DEEP_T, np.where(wake, ON, self.target))
        self.target[on & ~sleep] = ON
        return self.target.copy(), np.full(self.sim.n_m, self.sim.net.default_tilt)


class Schedule:
    name = "schedule"

    def reset(self, sim):
        self.sim = sim
        zones = ["convention_center", "congress_ave", "second_street", "rainey", "east_6th"]
        ev = sim.sched[sim.d]["schedule"]
        self.windows = [np.array(ev.get(z, [])) for z in zones]

    def act(self, o):
        h = o["hour"]
        on_z = np.array([bool(len(w)) and bool(((h >= w[:, 0] - 1.0) & (h <= w[:, 1] + 0.75)).any())
                         for w in self.windows])
        return np.where(on_z[self.sim.small_zone], ON, DEEP_T), np.full(self.sim.n_m, self.sim.net.default_tilt)


def greedy_set(sim, pts, a, b, tilt, macro_up, tol=TOL, asleep=None):
    """Minimum set of active small cells (greedy, least-loaded first) keeping failures within tol of all-on.
    Cells in `asleep` are tried first, so an equally good configuration keeps the current one (less churn)."""
    net = sim.net
    state = np.full(sim.n_s, ACTIVE)
    r = net.step(pts, a, b, tilt, state, macro_up)
    base = r["fail"]; users = max(r["users"], 1.0)
    key = r["users_c"][sim.n_m:].astype(float)
    if asleep is not None:
        key = key - 1e6 * asleep
    order = np.argsort(key)
    for c in order:                      # total extra failures vs all-on stay within tol (not per cell)
        state[c] = DEEP
        r2 = net.step(pts, a, b, tilt, state, macro_up)
        if r2["fail"] > base + tol * users:
            state[c] = ACTIVE
    return state == ACTIVE


def coverage_guard(sim):
    """Small cells that are the only usable coverage (SINR >= threshold) of some street points when every small
    cell sleeps. Users can appear there unannounced, so these cells may only use light sleep (wakes in one step)."""
    net = sim.net
    pts = np.arange(len(net.xy))
    tilt = np.full(sim.n_m, net.default_tilt)
    r = net.step(pts, np.full(len(pts), 1e-3), np.zeros(len(pts)), tilt, np.full(sim.n_s, DEEP), sim.macro_up)
    hole = r["sinr_db"] < 10 * np.log10(net.cov_lin)
    r_on = net.step(pts, np.full(len(pts), 1e-3), np.zeros(len(pts)), tilt, np.full(sim.n_s, ACTIVE), sim.macro_up)
    serv = r_on["serv"][hole] - sim.n_m
    serv = serv[serv >= 0]
    return np.bincount(serv, minlength=sim.n_s) >= 5      # at least 5 street points (125 m^2)


class Oracle:
    name = "oracle"

    def reset(self, sim):
        self.sim = sim

    def act(self, o):
        s = self.sim
        pts, a, b = s.users(s.d, o["k"], s.scale)
        need = greedy_set(s, pts, a, b, s.tilt, s.macro_up)
        return np.where(need, ON, DEEP_T), np.full(s.n_m, s.net.default_tilt)


class Predictive:
    name = "predictive_ai"

    def __init__(self, tol=TOL, hold=3, guard=True):
        self.tol, self.hold, self.guard_on = tol, hold, guard   # hold: sleep only after 15 min not needed

    def reset(self, sim):
        self.sim = sim
        self.idle = np.zeros(sim.n_s, int)
        self.guard = coverage_guard(sim) if self.guard_on else np.zeros(sim.n_s, bool)

    def act(self, o):
        s = self.sim
        tilt = np.full(s.n_m, s.net.default_tilt)
        if o["k"] == 0:
            return np.full(s.n_s, ON), tilt
        km = o["k"] - 1
        pts, a, b = s.users(s.d, km, s.scale)
        asleep = o["state"] != ACTIVE
        need_now = greedy_set(s, pts, a, b, tilt, s.macro_up, self.tol, asleep)
        # predicted crowd at k+2: last step's users re-weighted per zone by forecast / current count
        ratio = np.clip((o["forecast"] + 1) / (o["counts"] + 1), 0.3, 4.0)
        base = s.scale if s.scale is not None else np.ones(s.Z)
        pf, af, bf = s.days.step(s.d, km, base * ratio)
        need_fut = greedy_set(s, pf, af, bf, tilt, s.macro_up, self.tol, asleep)
        need = need_now | need_fut
        self.idle = np.where(need, 0, self.idle + 1)
        need = need | ((o["state"] == ACTIVE) & (self.idle < self.hold))      # keep on until idle for `hold` steps
        soon = (o["sched"][:, 0] < 0.5) | ((o["sched"][:, 1] < 0.5) & (o["sched"][:, 2] > 0))   # per zone
        light = soon[s.small_zone]
        tgt = np.where(need, ON, np.where(light, LIGHT_T, DEEP_T))
        asleep = (o["state"] == LIGHT_S) | (o["state"] == DEEP)
        tgt[asleep & ~need] = np.where(o["state"][asleep & ~need] == LIGHT_S, LIGHT_T, DEEP_T)   # stay as is
        tgt[self.guard & (tgt == DEEP_T)] = LIGHT_T     # sole coverage of some street: light sleep only
        # a cell already waking that is still needed keeps waking
        tgt[(o["state"] == WAKING) & need] = ON
        return tgt, tilt


class PPOController:
    name = "ppo"

    def __init__(self, model, control_tilt=True):
        self.model, self.control_tilt = model, control_tilt

    def reset(self, sim):
        self.sim = sim

    def act(self, o):
        a, _ = self.model.predict(obs_vector(o, self.sim), deterministic=True)
        n_s = self.sim.n_s
        tilt = a[n_s:] if self.control_tilt else np.full(self.sim.n_m, self.sim.net.default_tilt)
        return np.asarray(a[:n_s]), np.asarray(tilt)
