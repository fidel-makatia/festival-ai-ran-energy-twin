"""Network layout: 4 rooftop macro sites x 3 sectors (always on, tilt controllable) and 14 street-level small cells
at the event hot spots (can sleep). Writes 02_network/network.json and a plan figure.

Macro: each site snaps to the nearest rooftop of suitable height within snap_radius of its target; each sector
panel sits on the roof edge it faces. Small cells: poles on street centre lines inside each hot spot, spread out
(farthest-point sampling), facing the hot-spot centre.
"""
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p, save_json  # noqa: E402

warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")


def macro_sites(cfg, fp):
    m = cfg["network"]["macro"]
    sites = []
    for i, (tx, ty) in enumerate(m["targets_xy"]):
        pt = Point(tx, ty)
        cand = fp[(fp.height_m >= m["min_roof_m"]) & (fp.height_m <= m["max_roof_m"])].copy()
        cand["d"] = cand.geometry.distance(pt)
        cand = cand[cand.d <= m["snap_radius_m"]].sort_values("d")
        if not len(cand):
            sites.append({"id": i, "x": float(tx), "y": float(ty), "z": m["fallback_pole_height_m"], "kind": "pole",
                          "sector_xy": [[tx, ty]] * 3})
            continue
        b = cand.iloc[0]
        rp = b.geometry.representative_point()
        sec_xy = []
        for az in m["sector_azimuths_deg"]:
            a = np.deg2rad(az)
            ray = LineString([(rp.x, rp.y), (rp.x + 1000 * np.cos(a), rp.y + 1000 * np.sin(a))])
            hit = ray.intersection(b.geometry.exterior)
            pts = [hit] if hit.geom_type == "Point" else [q for q in getattr(hit, "geoms", []) if q.geom_type == "Point"]
            e = min(pts, key=lambda q: q.distance(rp)) if pts else rp
            sec_xy.append([e.x - 0.5 * np.cos(a), e.y - 0.5 * np.sin(a)])
        sites.append({"id": i, "x": rp.x, "y": rp.y, "z": float(b.height_m) + m["mast_above_roof_m"],
                      "kind": "rooftop", "roof_m": float(b.height_m), "sector_xy": sec_xy})
    secs = []
    for st in sites:
        for k, az in enumerate(m["sector_azimuths_deg"]):
            x, y = st["sector_xy"][k]
            secs.append({"name": f"m{st['id']}_{k}", "site": st["id"], "x": float(x), "y": float(y), "z": st["z"],
                         "az_deg": float(az), "kind": "macro"})
    return sites, secs


def small_cells(cfg, fp, streets):
    s = cfg["network"]["small"]
    blds = unary_union(list(fp.geometry)).buffer(2.0)
    pts = []
    for g in streets.geometry:
        for ln in (g.geoms if g.geom_type == "MultiLineString" else [g]):
            L = ln.length
            for d in np.arange(0, L, 5.0):
                q = ln.interpolate(d)
                if not blds.contains(q):
                    pts.append((q.x, q.y))
    pts = np.array(pts)
    cells = []
    for name, n in s["per_hotspot"].items():
        (cx, cy), r = cfg["traffic"]["hotspots"][name]
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        cand = pts[d <= 1.3 * r]
        if len(cand) < n:
            cand = pts[np.argsort(d)[:max(n, 20)]]
        # farthest-point sampling, starting from the point nearest the centre
        chosen = [cand[np.argmin(np.hypot(cand[:, 0] - cx, cand[:, 1] - cy))]]
        while len(chosen) < n:
            dd = np.min([np.hypot(cand[:, 0] - c[0], cand[:, 1] - c[1]) for c in chosen], 0)
            chosen.append(cand[np.argmax(dd)])
        for k, (x, y) in enumerate(chosen):
            az = np.degrees(np.arctan2(cy - y, cx - x)) if np.hypot(cx - x, cy - y) > 5 else 90.0 * k
            cells.append({"name": f"s_{name}_{k}", "hotspot": name, "x": float(x), "y": float(y),
                          "z": float(s["height_m"]), "az_deg": float(az), "kind": "small"})
    return cells


def main():
    cfg = load_config()
    sd = p(cfg["scene"]["dir"])
    fp = gpd.read_file(sd / "buildings.geojson")
    streets = gpd.read_file(sd / "streets.geojson")
    sites, macro = macro_sites(cfg, fp)
    small = small_cells(cfg, fp, streets)
    net = {"sites": sites, "macro": macro, "small": small}
    save_json(net, "02_network/network.json")
    for st in sites:
        print(f"site {st['id']}: {st['kind']} at ({st['x']:.0f}, {st['y']:.0f}), antenna {st['z']:.0f} m")
    print(f"{len(macro)} macro sectors, {len(small)} small cells")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8))
    fp.plot(ax=ax, color="#c9ccd1", edgecolor="#9a9ea5", linewidth=0.3)
    streets.plot(ax=ax, color="#e7e9ec", linewidth=1.0)
    for name, ((cx, cy), r) in cfg["traffic"]["hotspots"].items():
        ax.add_patch(plt.Circle((cx, cy), r, color="#ff8c28", alpha=0.18))
        ax.text(cx, cy + r + 8, name.replace("_", " "), ha="center", fontsize=9)
    for s in macro:
        a = np.deg2rad(s["az_deg"])
        ax.annotate("", (s["x"] + 40 * np.cos(a), s["y"] + 40 * np.sin(a)), (s["x"], s["y"]),
                    arrowprops=dict(arrowstyle="->", color="#1f5fbf", lw=1.5))
    ax.scatter([s["x"] for s in sites], [s["y"] for s in sites], marker="^", s=90, color="#1f5fbf", label="macro site (3 sectors)", zorder=5)
    ax.scatter([c["x"] for c in small], [c["y"] for c in small], s=30, color="#e0561b", label="small cell (can sleep)", zorder=5)
    hs = cfg["area"]["half_size_m"]
    ax.set_xlim(-hs, hs); ax.set_ylim(-hs, hs); ax.set_aspect("equal")
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.legend(loc="lower left")
    ax.set_title("Network layout, downtown Austin twin (simulation)")
    fig.savefig(p("02_network/layout.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
