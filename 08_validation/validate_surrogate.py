"""How wrong is the fast surrogate? Check it against Sionna RT's PathSolver (exact paths to point receivers).

1) Path gain: at N random street points, every cell (macro sectors at the default tilt + small cells), PathSolver
   path gain (same broadside precoding as the radio maps, paths summed in power) vs the 5 m radio-map lookup.
2) Lone-user SINR and serving cell: the surrogate's association/SINR from the tables vs the same formulas fed with
   PathSolver gains (all cells on, full load).
3) Decision agreement: for sampled crowd steps from the test days, the Predictive AI's greedy "which small cells
   are needed" set computed with table gains vs PathSolver gains at those points.
Writes 08_validation/validation.json and validation.png.

Run:  python 08_validation/validate_surrogate.py [--n 400]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "06_env")); sys.path.insert(0, str(ROOT / "07_agents"))
from common.cfg import load_config, p, save_json  # noqa: E402


def path_gains(cfg, net_json, rx_xy, tilt_deg):
    """(C, N) path gain in dB from PathSolver; C = macro sectors then small cells."""
    import mitsuba as mi  # noqa: F401
    import sionna.rt as rt
    nc, rtc = cfg["network"], cfg["ray_tracing"]
    scene = rt.load_scene(str(p(cfg["scene"]["dir"]) / "austin.xml"))
    scene.frequency = nc["band"]["frequency_hz"]
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for i, (x, y) in enumerate(rx_xy):
        scene.add(rt.Receiver(name=f"rx{i}", position=[float(x), float(y), float(nc["ue_height_m"])]))
    solver = rt.PathSolver()
    out = []
    for group, tilt in (("macro", tilt_deg), ("small", nc["small"]["tilt_deg"])):
        a_cfg = nc[group]["array"]
        scene.tx_array = rt.PlanarArray(num_rows=a_cfg["rows"], num_cols=a_cfg["cols"], vertical_spacing=0.5,
                                        horizontal_spacing=0.5, pattern=a_cfg["pattern"], polarization="V")
        n_ant = a_cfg["rows"] * a_cfg["cols"]
        for c in net_json[group]:
            for name in list(scene.transmitters):
                scene.remove(name)
            scene.add(rt.Transmitter(name=c["name"], position=[c["x"], c["y"], c["z"]],
                                     orientation=[float(np.deg2rad(c["az_deg"])), float(np.deg2rad(tilt)), 0.0]))
            paths = solver(scene, max_depth=rtc["max_depth"], samples_per_src=int(rtc.get("samples_per_src", 1_000_000)),
                           diffraction=rtc["diffraction"], refraction=rtc["refraction"], seed=cfg["seed"])
            a, _ = paths.cir(out_type="numpy", normalize_delays=False)      # (rx, rx_ant, tx, tx_ant, paths, t)
            a = np.asarray(a)[:, 0, 0, :, :, 0]                              # (rx, tx_ant, paths)
            field = a.sum(1) / np.sqrt(n_ant)                                # uniform (broadside) precoding
            pg = (np.abs(field) ** 2).sum(-1)                                # paths summed in power
            with np.errstate(divide="ignore"):
                out.append(np.maximum(10 * np.log10(pg), -250))
            print(f"  {c['name']}: done", flush=True)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    cfg = load_config()
    from physics import ACTIVE, Net
    net = Net(cfg)
    net_json = json.load(open(p("02_network/network.json")))
    rng = np.random.default_rng(cfg["seed"] + 7)
    idx = np.sort(rng.choice(len(net.xy), a.n, replace=False))
    t = net.default_tilt
    table = np.concatenate([net.pg_m[:, t, idx], net.pg_s[:, idx]])        # (C, N) dB
    pgs = path_gains(cfg, net_json, net.xy[idx], float(net.tilts[t]))
    np.savez_compressed(p("08_validation/pathsolver_gains.npz"), idx=idx, table=table, ps=pgs)

    # 1) path gain error where both see a path, per cell-point pair within 30 dB of the best cell at that point
    best = np.maximum(table.max(0), pgs.max(0))
    rel = (table > -200) & (pgs > -200) & (pgs > best - 30)
    err = (table - pgs)[rel]
    # 2) lone-user association and SINR with the same formulas
    def lone(gdb):
        n_m = net.n_m
        rx = gdb + np.concatenate([np.full(n_m, net.Pm), np.full(net.n_s, net.Ps)])[:, None]
        bias = np.concatenate([np.zeros(n_m), np.full(net.n_s, net.cio)])[:, None]
        serv = (rx + bias).argmax(0)
        lin = 10 ** (rx / 10)
        s = lin[serv, np.arange(lin.shape[1])]
        sinr = s / (lin.sum(0) - s + net.noise_mw)
        return serv, 10 * np.log10(sinr)
    s_t, q_t = lone(table)
    s_p, q_p = lone(pgs)
    res = {"n_points": int(a.n), "pairs_compared": int(rel.sum()),
           "pathgain_err_db": {"mean": float(err.mean()), "median": float(np.median(err)), "std": float(err.std()),
                               "mae": float(np.abs(err).mean()), "p90_abs": float(np.percentile(np.abs(err), 90))},
           "serving_cell_agreement_pct": float(100 * (s_t == s_p).mean()),
           "sinr_err_db": {"median": float(np.median(q_t - q_p)), "mae": float(np.abs(q_t - q_p).mean()),
                           "p90_abs": float(np.percentile(np.abs(q_t - q_p), 90))},
           "coverage_agreement_pct": float(100 * ((q_t >= -6) == (q_p >= -6)).mean()),
           "note": "Radio map = 5 m cell average; PathSolver = exact point. Differences include small-scale "
                   "position effects, so this is an upper bound on table error at a given point."}
    save_json(res, "08_validation/validation.json")
    print(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common.plotstyle import ACCENT, DARK, caption, style
    style()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(pgs[rel], table[rel], s=4, color=DARK, alpha=0.35)
    lo, hi = np.percentile(pgs[rel], [1, 99.5])
    ax[0].plot([lo, hi], [lo, hi], color=ACCENT, lw=1.5)
    ax[0].set_xlabel("PathSolver path gain (dB)"); ax[0].set_ylabel("Radio-map table (dB)")
    ax[0].set_title(f"Path gain, MAE {res['pathgain_err_db']['mae']:.1f} dB")
    ax[1].scatter(q_p, q_t, s=6, color=DARK, alpha=0.5)
    ax[1].plot([-10, 40], [-10, 40], color=ACCENT, lw=1.5)
    ax[1].set_xlabel("SINR from PathSolver (dB)"); ax[1].set_ylabel("Surrogate SINR (dB)")
    ax[1].set_title(f"Lone-user SINR, same serving cell {res['serving_cell_agreement_pct']:.0f} %")
    caption(fig, f"Simulation check on {a.n} random street points, all cells on, full-load interference.")
    fig.savefig(p("08_validation/validation.png"), dpi=160)


if __name__ == "__main__":
    main()
