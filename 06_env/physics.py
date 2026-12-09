"""Fast network physics on the ray-traced tables (the surrogate). One call = one 5-min step, ~1 ms.

Per step, for the active users (grid points with multiplicity, split into downloaders and live-video uploaders):
  1. received power from every active cell = Tx power + ray-traced path gain (macro: at the sector's chosen tilt)
  2. association: strongest cell, small cells favoured by a cell individual offset (CIO)
  3. DL SINR with load-weighted interference from the other active cells (2 fixed-point iterations on load)
  4. spectral efficiency: truncated Shannon (alpha, SE max); 0 below the coverage threshold
  5. per cell, users are admitted best-first until the cell's DL (UL) time budget is used up: a user who is not
     admitted is below the QoS target (DL 5 Mbps; uploaders also UL 2 Mbps)
  6. energy: macro sector = ratio x (idle + slope x load); small cell active = idle + slope x load,
     light sleep / deep sleep / waking from the config
"""
from __future__ import annotations

import numpy as np

from common.cfg import load_config, p

ACTIVE, LIGHT, DEEP, WAKING = 0, 1, 2, 3


def thermal_dbm(bw_hz, nf_db):
    return -174 + 10 * np.log10(bw_hz) + nf_db


class Net:
    def __init__(self, cfg=None):
        cfg = cfg or load_config()
        self.cfg = cfg
        g = np.load(p("03_raytrace/pathgain.npz"))
        d = np.load(p("04_traffic/days.npz"))
        flat = d["point_flat"]                                     # street grid points (flat index into grid)
        ny, nx = g["street"].shape
        iy, ix = flat // nx, flat % nx
        nc = cfg["network"]
        self.Pm, self.Ps = nc["macro"]["tx_power_dbm"], nc["small"]["tx_power_dbm"]
        self.pg_m = g["macro"][:, :, iy, ix].astype(np.float32)   # (12, T, P) dB
        self.pg_s = g["small"][:, iy, ix].astype(np.float32)      # (14, P)
        self.n_m, self.n_t = self.pg_m.shape[:2]
        self.n_s = self.pg_s.shape[0]
        # linear received power (mW) per cell / tilt / point, precomputed once (float32 for speed)
        self.lin_m = (10 ** ((self.Pm + self.pg_m) / 10)).astype(np.float32)        # (12, T, P)
        self.lin_s = (10 ** ((self.Ps + self.pg_s) / 10)).astype(np.float32)        # (14, P)
        self.tilts = g["tilts"]
        self.xy = np.stack([g["xs"][ix], g["ys"][iy]], 1)
        bw = nc["band"]["bandwidth_hz"]
        self.noise_mw = 10 ** (thermal_dbm(bw, nc["band"]["noise_figure_db"]) / 10)
        L = cfg["link"]
        self.alpha, self.se_max = L["alpha"], L["se_max_bps_hz"]
        self.cap_dl = bw * L["dl_fraction"] / 1e6                 # Mbps per (b/s/Hz) of SE
        self.cap_ul = bw * (1 - L["dl_fraction"]) / 1e6
        self.ue_dbm, self.iot = L["ue_power_dbm"], L["ul_iot_db"]
        self.ul_frac_bw = L["ul_alloc_mhz"] * 1e6 / bw
        self.noise_ul_mw = 10 ** (thermal_dbm(L["ul_alloc_mhz"] * 1e6, nc["band"]["noise_figure_db"]) / 10)
        self.dl_duty, self.ul_duty = L["dl_duty"], L["ul_duty"]
        self.cio = L["cio_small_db"]
        self.cov_lin = 10 ** (cfg["qos"]["coverage_sinr_db"] / 10)
        self.dl_t, self.ul_t = cfg["qos"]["min_user_mbps"], cfg["qos"]["min_ul_mbps"]
        pw = cfg["power"]
        self.pw = pw
        self.ratio = pw["macro_to_small_ratio"]
        self.kwh_per_unit = pw["small_full_load_w"] / 1000 * cfg["traffic"]["step_min"] / 60
        self.default_tilt = int(np.argmin(np.abs(self.tilts - 6)))

    # ------------------------------------------------------------------ one step
    def step(self, pts, n_dl, n_ul, tilt_idx, small_state, macro_up=None):
        """pts: unique point indices (U,); n_dl / n_ul: users there without / with live upload (U,);
        tilt_idx (12,); small_state (14,) in {ACTIVE, LIGHT, DEEP, WAKING}; macro_up (12,) bool (site outage test).
        Returns a dict of per-cell loads, users, failures and energy."""
        U = len(pts)
        on_s = small_state == ACTIVE
        on_m = np.ones(self.n_m, bool) if macro_up is None else macro_up
        on = np.concatenate([on_m, on_s])
        lin = np.concatenate([self.lin_m[np.arange(self.n_m), tilt_idx][:, pts], self.lin_s[:, pts]])   # (C, U) mW
        lin = lin * on[:, None]
        bias = np.concatenate([np.ones(self.n_m), np.full(self.n_s, 10 ** (self.cio / 10))]).astype(np.float32)
        serv = (lin * bias[:, None]).argmax(0)                                       # (U,)
        ar = np.arange(U)
        s_mw = lin[serv, ar]
        n_tot = n_dl + n_ul
        C = len(on)
        load = on.astype(float)
        for _ in range(2):
            interf = (lin * load[:, None]).sum(0) - s_mw * load[serv]
            sinr = s_mw / (interf + self.noise_mw)
            se = np.where(sinr >= self.cov_lin, np.minimum(self.alpha * np.log2(1 + sinr), self.se_max), 0.0)
            r_dl = se * self.cap_dl                                                  # Mbps if alone
            cost = np.where(r_dl > 0, self.dl_duty * self.dl_t / np.maximum(r_dl, 1e-9), np.inf)   # time share
            demand = np.bincount(serv, weights=np.where(np.isfinite(cost), cost, 0) * n_tot, minlength=C)
            load = np.where(on, np.minimum(demand, 1.0), 0.0)
        fail_dl, rho_dl = self._admit(serv, cost, n_tot, C)
        # UL for uploaders: SINR from UE power, path gain to the serving cell, IoT rising with neighbour load
        ptx_mw = np.where(serv < self.n_m, 10 ** (self.Pm / 10), 10 ** (self.Ps / 10))
        g_lin = s_mw / ptx_mw                                                        # serving path gain (linear)
        mean_load = load[on].mean() if on.any() else 0.0
        iot = self.iot[0] + (self.iot[1] - self.iot[0]) * mean_load
        sinr_ul = 10 ** ((self.ue_dbm - iot) / 10) * g_lin / self.noise_ul_mw
        se_ul = np.where(sinr_ul >= self.cov_lin, np.minimum(self.alpha * np.log2(1 + sinr_ul), self.se_max), 0.0)
        r_ul = se_ul * self.cap_ul * self.ul_frac_bw                                   # Mbps on its allocation
        cost_ul = np.where(r_ul > 0, self.ul_duty * self.ul_t / np.maximum(r_ul, 1e-9) * self.ul_frac_bw, np.inf)
        fail_ul, rho_ul = self._admit(serv, cost_ul, n_ul, C)
        # a user fails if DL fails, or (uploader) UL fails; assume DL and UL failures fall on the same users first
        frac_dl = np.where(n_tot > 0, fail_dl / np.maximum(n_tot, 1e-9), 0)
        fail = np.maximum(fail_dl, np.minimum(n_tot, fail_ul + frac_dl * n_dl))
        # energy (units of one small cell at full load)
        rho = np.maximum(rho_dl, rho_ul)
        pw = self.pw
        e_m = np.where(on_m, self.ratio * (pw["macro_active_idle"] + pw["macro_active_slope"] * rho[:self.n_m]), 0.0)
        e_s = np.select([small_state == ACTIVE, small_state == LIGHT, small_state == DEEP, small_state == WAKING],
                        [pw["small_active_idle"] + pw["small_active_slope"] * rho[self.n_m:], pw["small_light_sleep"],
                         pw["small_deep_sleep"], pw["small_active_idle"]])
        users_c = np.bincount(serv, weights=n_tot, minlength=C)
        fail_c = np.bincount(serv, weights=fail, minlength=C)
        return {"users": float(n_tot.sum()), "fail": float(fail.sum()), "fail_dl": float(fail_dl.sum()),
                "fail_ul": float(fail_ul.sum()), "rho": rho, "users_c": users_c, "fail_c": fail_c,
                "e_macro": float(e_m.sum()), "e_small": float(e_s.sum()), "e_cells": np.concatenate([e_m, e_s]),
                "sinr_db": 10 * np.log10(np.maximum(sinr, 1e-12)), "serv": serv, "r_dl": r_dl, "n": n_tot}

    @staticmethod
    def _admit(serv, cost, n, C):
        """Best-first admission per cell within a time budget of 1. Returns failing users per point, cell load."""
        with np.errstate(invalid="ignore"):
            return Net._admit_(serv, cost, n, C)

    @staticmethod
    def _admit_(serv, cost, n, C):
        order = np.lexsort((cost, serv))
        s_o, c_o, n_o = serv[order], cost[order], n[order]
        use = np.where(np.isfinite(c_o), c_o * n_o, np.inf)
        cum = np.cumsum(np.where(np.isfinite(use), use, 0.0))
        start = np.searchsorted(s_o, np.arange(C))
        base = np.concatenate([[0.0], cum])[start]                                  # cumulative before each cell
        before = cum - use - base[s_o]                                              # time used by better users
        room = np.clip(1.0 - before, 0, None)
        ok = np.where(np.isfinite(c_o), np.minimum(n_o, room / np.maximum(c_o, 1e-12)), 0.0)
        fail_o = n_o - ok
        fail = np.empty_like(fail_o); fail[order] = fail_o
        rho = np.minimum(np.bincount(s_o, weights=np.where(np.isfinite(use), use, 0.0), minlength=C), 1.0)
        return fail, rho


class Days:
    """Synthetic days, aggregated per step to unique points with downloader / uploader counts and zone mix."""

    def __init__(self):
        d = np.load(p("04_traffic/days.npz"))
        self.sets = d["sets"]
        self.counts = d["counts"]                       # (D, K, 6)
        self.zones = list(d["zones"])
        lens = d["lens"]
        self.D, self.K = lens.shape
        off = np.concatenate([[0], np.cumsum(lens.ravel())])
        self._u, self._up, self._z, self._off = d["users"], d["upl"], d["zone"], off
        self.n_points = len(d["point_flat"])

    def step(self, day, k, zone_scale=None):
        """-> pts, n_dl, n_ul, plus per-point zone counts (U, 6). zone_scale (6,) rescales each zone's users."""
        i = day * self.K + k
        u, up, z = self._u[self._off[i]:self._off[i + 1]], self._up[self._off[i]:self._off[i + 1]], \
            self._z[self._off[i]:self._off[i + 1]]
        w = np.ones(len(u)) if zone_scale is None else zone_scale[z]
        pts, inv = np.unique(u, return_inverse=True)
        n_dl = np.bincount(inv, weights=w * ~up, minlength=len(pts))
        n_ul = np.bincount(inv, weights=w * up, minlength=len(pts))
        return pts, n_dl, n_ul
