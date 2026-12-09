"""Ray-traced path-gain tables (Sionna RT RadioMapSolver): every cell x every macro tilt x every 5 m grid point.

The expensive physics, done once. The fast environment (06_env) only looks these tables up.
  macro: 12 sectors x 5 tilts, 4x8 TR 38.901 panel, broadside beam, downtilt = mechanical/electrical tilt
  small: 14 cells, 2x2 TR 38.901 panel, fixed 10 deg downtilt, 8 m poles
Writes 03_raytrace/pathgain.npz (float16 dB, -250 = no path) + masks (outdoor, street-level user points).

Run:  python 03_raytrace/radiomaps.py [--quick]
"""
import json
import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely import contains_xy
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p, seed_everything  # noqa: E402

warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")
QUICK = "--quick" in sys.argv


def masks(cfg, xs, ys):
    sd = p(cfg["scene"]["dir"])
    fp = gpd.read_file(sd / "buildings.geojson")
    st = gpd.read_file(sd / "streets.geojson")
    xx, yy = np.meshgrid(xs, ys)
    inside = contains_xy(unary_union(list(fp.geometry)), xx, yy)
    water_p = sd / "water.geojson"
    wet = np.zeros_like(inside)
    if water_p.exists():
        wet = contains_xy(unary_union(list(gpd.read_file(water_p).geometry)), xx, yy)
    near = contains_xy(unary_union(list(st.geometry)).buffer(12.0), xx, yy)
    outdoor = ~inside & ~wet
    return outdoor, outdoor & near


def main():
    import mitsuba as mi  # noqa: F401
    import sionna.rt as rt
    cfg = load_config()
    seed_everything(cfg["seed"])
    net = json.load(open(p("02_network/network.json")))
    nc, rtc, hs = cfg["network"], cfg["ray_tracing"], cfg["area"]["half_size_m"]
    scene = rt.load_scene(str(p(cfg["scene"]["dir"]) / "austin.xml"))
    scene.frequency = nc["band"]["frequency_hz"]
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    solver = rt.RadioMapSolver()
    spt = int(rtc["samples_per_tx"] // (10 if QUICK else 1))

    def run(cells, power_dbm, tilt_deg):
        for name in list(scene.transmitters):
            scene.remove(name)
        for c in cells:
            scene.add(rt.Transmitter(name=c["name"], position=[c["x"], c["y"], c["z"]],
                                     orientation=[float(np.deg2rad(c["az_deg"])), float(np.deg2rad(tilt_deg)), 0.0],
                                     power_dbm=float(power_dbm)))
        rm = solver(scene, center=[0.0, 0.0, float(nc["ue_height_m"])], orientation=[0.0, 0.0, 0.0],
                    size=[2.0 * hs, 2.0 * hs], cell_size=[rtc["cell_size_m"], rtc["cell_size_m"]],
                    samples_per_tx=spt, max_depth=rtc["max_depth"], diffraction=rtc["diffraction"],
                    refraction=rtc["refraction"], seed=cfg["seed"])
        pg = np.array(rm.path_gain)                                 # (n_tx, ny, nx), linear
        with np.errstate(divide="ignore"):
            db = 10 * np.log10(pg)
        return np.maximum(db, -250).astype(np.float16), np.array(rm.cell_centers)

    t0 = time.time()
    m = nc["macro"]
    scene.tx_array = rt.PlanarArray(num_rows=m["array"]["rows"], num_cols=m["array"]["cols"], vertical_spacing=0.5,
                                    horizontal_spacing=0.5, pattern=m["array"]["pattern"], polarization="V")
    macro = []
    for tilt in m["tilts_deg"]:
        db, centers = run(net["macro"], m["tx_power_dbm"], tilt)
        macro.append(db)
        print(f"  macro tilt {tilt} deg: {len(net['macro'])} sectors, {time.time() - t0:.0f} s", flush=True)
    macro = np.stack(macro, 1)                                      # (12, n_tilt, ny, nx)
    s = nc["small"]
    scene.tx_array = rt.PlanarArray(num_rows=s["array"]["rows"], num_cols=s["array"]["cols"], vertical_spacing=0.5,
                                    horizontal_spacing=0.5, pattern=s["array"]["pattern"], polarization="V")
    small, _ = run(net["small"], s["tx_power_dbm"], s["tilt_deg"])
    print(f"  small cells: {len(net['small'])}, {time.time() - t0:.0f} s", flush=True)

    xs, ys = centers[0, :, 0], centers[:, 0, 1]
    outdoor, street = masks(cfg, xs, ys)
    np.savez_compressed(p("03_raytrace/pathgain.npz"), macro=macro, small=small, xs=xs, ys=ys, outdoor=outdoor,
                        street=street, tilts=np.array(m["tilts_deg"]), quick=QUICK)
    cov = (np.maximum(macro.max((0, 1)), small.max(0)) > -140)[street]
    print(f"pathgain.npz: grid {len(ys)} x {len(xs)}, {street.sum()} street points, "
          f"{100 * cov.mean():.1f} % of them with a path from some cell; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
