"""OpenStreetMap -> Sionna RT scene for downtown Austin.

Writes (under config scene.dir):
  meshes/buildings.ply, meshes/ground.ply, meshes/water.ply
  austin.xml                      Mitsuba/Sionna scene
  buildings.geojson               footprints + heights (local metres)
  streets.geojson                 drivable street centre lines (local metres), one row per segment
  scene_meta.json                 origin, CRS, counts, height-source statistics

Heights: City of Austin 2013 footprints (max_height, ft) first; for OSM-only buildings: OSM `height` (m, or feet if marked), else max height of overlapping `building:part`,
else `building:levels` x level_height, else the default. The source of every height is recorded.
Upgrade path: City of Austin open-data footprints / USGS 3DEP lidar heights (see README).

Run:  python 01_scene/build_scene.py
"""
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import trimesh
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import load_config, p, save_json  # noqa: E402


def parse_len(v):
    """'45', '45 m', "120'", '120 ft' -> metres (float) or None."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower().replace(",", ".")
    m = re.match(r"^([0-9]*\.?[0-9]+)", s)
    if not m:
        return None
    x = float(m.group(1))
    if "'" in s or "ft" in s or "feet" in s:
        x *= 0.3048
    return x


def parse_num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)", str(v))
    return float(m.group(1)) if m else None


def polys(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out += polys(g)
        return out
    return []


COA_DATASET = "https://data.austintexas.gov/resource/3qcc-8uhz.geojson"   # Building Footprints Year 2013


def load_coa_footprints(bbox, crs):
    """City of Austin 'Building Footprints Year 2013' inside bbox (cached). Heights: max_height [ft]."""
    import json
    import urllib.parse
    import urllib.request
    cache = p("01_scene/coa_cache/footprints_2013_bbox.geojson")
    if not cache.exists():
        left, bottom, right, top = bbox
        q = urllib.parse.urlencode({
            "$where": f"within_box(the_geom, {top}, {left}, {bottom}, {right})", "$limit": 20000})
        try:
            with urllib.request.urlopen(f"{COA_DATASET}?{q}", timeout=120) as r:
                data = json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            print("City of Austin footprints unavailable, using OSM only:", e)
            return None
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
    d = gpd.read_file(cache)
    if d.crs is None:
        d = d.set_crs("EPSG:4326")
    d = d[d["feature"].astype(str).str.lower() != "courtyard"].copy()
    h = gpd.pd.to_numeric(d["max_height"], errors="coerce")
    h = h.where((h > 0) & (h < 2000)) * 0.3048
    d["height_m"] = h
    d = d[d.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    return d.to_crs(crs)[["geometry", "height_m"]].copy()


def flat_mesh(geom, z=0.0):
    meshes = []
    for poly in polys(geom):
        if poly.area < 1.0:
            continue
        v2, f = trimesh.creation.triangulate_polygon(poly)
        v3 = np.column_stack([v2, np.full(len(v2), z)])
        meshes.append(trimesh.Trimesh(v3, f, process=True))
    m = trimesh.util.concatenate(meshes)
    m.fix_normals()
    # make every face point up (+z)
    flip = m.face_normals[:, 2] < 0
    if flip.any():
        faces = m.faces.copy()
        faces[flip] = faces[flip][:, ::-1]
        m = trimesh.Trimesh(m.vertices, faces, process=True)
    return m


def main():
    cfg = load_config()
    a = cfg["area"]
    out_dir = p(cfg["scene"]["dir"])
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)

    lat0, lon0, hs = a["center_lat"], a["center_lon"], a["half_size_m"]
    dlat = (hs + 60) / 111_320.0
    dlon = (hs + 60) / (111_320.0 * np.cos(np.deg2rad(lat0)))
    bbox = (lon0 - dlon, lat0 - dlat, lon0 + dlon, lat0 + dlat)   # (left, bottom, right, top)

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(p("01_scene/osm_cache"))
    print("Downloading OSM buildings / water / streets ...")
    b = ox.features.features_from_bbox(bbox, tags={"building": True, "building:part": True})
    w = ox.features.features_from_bbox(bbox, tags={"natural": "water", "water": True})
    g = ox.graph.graph_from_bbox(bbox, network_type="drive", simplify=True, truncate_by_edge=True)

    crs = b.estimate_utm_crs()
    b = b.to_crs(crs)
    w = w.to_crs(crs)
    g = ox.projection.project_graph(g, to_crs=crs)
    origin = gpd.GeoSeries(gpd.points_from_xy([lon0], [lat0]), crs="EPSG:4326").to_crs(crs).iloc[0]
    ox0, oy0 = origin.x, origin.y
    clip = box(ox0 - hs, oy0 - hs, ox0 + hs, oy0 + hs)

    b = b[b.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    is_part = b.get("building:part").notna() if "building:part" in b else np.zeros(len(b), bool)
    if "building" in b:
        is_part &= b["building"].isna()
    parts = b[is_part].copy()
    bld = b[~is_part].copy()

    def col(df, name):
        return df[name] if name in df else gpd.pd.Series([None] * len(df), index=df.index)

    parts["h"] = [parse_len(v) for v in col(parts, "height")]
    parts_h = parts[parts["h"].notna()]
    sidx = parts_h.sindex if len(parts_h) else None

    heights, sources = [], []
    for idx, row in bld.iterrows():
        h = parse_len(row.get("height"))
        src = "osm_height"
        if h is None and sidx is not None:
            cand = parts_h.iloc[list(sidx.query(row.geometry, predicate="intersects"))]
            if len(cand):
                h, src = float(cand["h"].max()), "osm_building_part"
        if h is None:
            lv = parse_num(row.get("building:levels"))
            if lv is not None:
                h, src = lv * a["level_height_m"], "osm_levels"
        if h is None:
            h, src = a["default_building_height_m"], "default"
        heights.append(max(h, a["min_building_height_m"]))
        sources.append(src)
    bld["height_m"] = heights
    bld["height_src"] = sources
    bld = bld[["geometry", "height_m", "height_src"]]

    # City of Austin 2013 footprints (heights from 2013 imagery, in feet) as the primary source;
    # OSM buildings that the 2013 data does not cover (newer construction) are added on top.
    coa = load_coa_footprints(bbox, crs)
    if coa is not None and len(coa):
        coa_union = unary_union(list(coa.geometry))
        keep_osm = []
        for _, r in bld.iterrows():
            ov = r.geometry.intersection(coa_union).area / max(r.geometry.area, 1e-6)
            keep_osm.append(ov < 0.5)
        newer = bld[np.array(keep_osm)]
        # CoA polygons with no height: borrow an overlapping OSM height if it is a real one
        osm_real = bld[bld["height_src"] != "default"]
        sidx2 = osm_real.sindex if len(osm_real) else None
        hs_, ss_ = [], []
        for _, r in coa.iterrows():
            if r.height_m is not None and not np.isnan(r.height_m):
                hs_.append(r.height_m); ss_.append("coa_2013")
                continue
            h, s = a["default_building_height_m"], "default"
            if sidx2 is not None:
                cand = osm_real.iloc[list(sidx2.query(r.geometry, predicate="intersects"))]
                if len(cand):
                    h, s = float(cand["height_m"].max()), "osm_for_coa"
            hs_.append(h); ss_.append(s)
        coa["height_m"] = np.maximum(hs_, a["min_building_height_m"])
        coa["height_src"] = ss_
        bld = gpd.GeoDataFrame(gpd.pd.concat([coa[["geometry", "height_m", "height_src"]], newer]), crs=crs)
        print(f"CoA polygons: {len(coa)}, OSM buildings added (not in 2013 data): {len(newer)}")

    # local coordinates, clipped to the box, cleaned
    rows = []
    for _, row in bld.iterrows():
        geom = row.geometry.buffer(0).intersection(clip)
        geom = geom.simplify(0.3, preserve_topology=True)
        for poly in polys(geom):
            if poly.area < 8.0:
                continue
            poly = Polygon(np.asarray(poly.exterior.coords) - [ox0, oy0],
                           [np.asarray(r.coords) - [ox0, oy0] for r in poly.interiors])
            rows.append({"height_m": row.height_m, "height_src": row.height_src, "geometry": poly})
    footprints = gpd.GeoDataFrame(rows, crs=None)
    # resolve overlaps between buildings: keep the taller one where they overlap
    footprints = footprints.sort_values("height_m", ascending=False).reset_index(drop=True)
    from shapely.strtree import STRtree
    accepted = []
    clean = []
    for _, r in footprints.iterrows():
        geom = r.geometry
        if accepted:
            tree = STRtree(accepted)
            hits = tree.query(geom, predicate="intersects")
            if len(hits):
                geom = geom.difference(unary_union([accepted[i] for i in hits]))
        geom = geom.buffer(0)
        for poly in polys(geom):
            if poly.area >= 8.0:
                poly = poly.buffer(-0.05, join_style=2).buffer(0.05, join_style=2) if poly.area > 20 else poly   # drop slivers
                for q in polys(poly):
                    clean.append({"height_m": r.height_m, "height_src": r.height_src, "geometry": q})
                    accepted.append(q)
    footprints = gpd.GeoDataFrame(clean, crs=None)
    print(f"{len(footprints)} building polygons; height sources: "
          f"{footprints['height_src'].value_counts().to_dict()}")

    meshes = []
    for _, r in footprints.iterrows():
        try:
            m = trimesh.creation.extrude_polygon(r.geometry, r.height_m)
            meshes.append(m)
        except Exception as e:  # noqa: BLE001
            print("skip polygon:", e)
    bmesh = trimesh.util.concatenate(meshes)
    bmesh.export(out_dir / "meshes/buildings.ply")

    # water and ground (ground = box minus water so the two surfaces never overlap)
    local_clip = box(-hs, -hs, hs, hs)
    water_geoms = []
    for geom in w.geometry:
        for poly in polys(geom.buffer(0).intersection(clip)):
            water_geoms.append(Polygon(np.asarray(poly.exterior.coords) - [ox0, oy0],
                                       [np.asarray(r.coords) - [ox0, oy0] for r in poly.interiors]))
    water = unary_union(water_geoms) if water_geoms else None
    water = water.difference(unary_union(list(footprints.geometry))) if water is not None else None
    ground = local_clip.difference(water) if water is not None and not water.is_empty else local_clip
    flat_mesh(ground).export(out_dir / "meshes/ground.ply")
    has_water = water is not None and water.area > 10
    if has_water:
        flat_mesh(water).export(out_dir / "meshes/water.ply")

    sc = cfg["scene"]
    # material ids must not equal shape names (Sionna strips the 'mat-' / 'mesh-' prefixes)
    mats = {"buildings": (f"itu_{sc['building_material']}", sc["building_material"], sc["building_thickness_m"]),
            "ground": (f"itu_{sc['ground_material']}", sc["ground_material"], 1.0),
            "water": (f"itu_{sc['water_material']}", sc["water_material"], 1.0)}
    shape_names = ["buildings", "ground"] + (["water"] if has_water else [])
    shapes = [(n, mats[n][0]) for n in shape_names]
    xml = '<scene version="2.1.0">\n'
    for mid, mtype, thick in {mats[n][0]: mats[n] for n in shape_names}.values():
        xml += f"""    <bsdf type="itu-radio-material" id="{mid}">
        <string name="type" value="{mtype}"/>
        <float name="thickness" value="{thick}"/>
    </bsdf>
"""
    for name, mat in shapes:
        xml += f"""    <shape type="ply" id="mesh-{name}">
        <string name="filename" value="meshes/{name}.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="{mat}" name="bsdf"/>
    </shape>
"""
    xml += "</scene>\n"
    (out_dir / "austin.xml").write_text(xml, encoding="utf-8")

    footprints.to_file(out_dir / "buildings.geojson", driver="GeoJSON")

    # streets: one row per drivable segment, local metres, clipped
    edges = ox.convert.graph_to_gdfs(g, nodes=False).reset_index()
    erows = []
    for i, e in edges.iterrows():
        geom = e.geometry.intersection(clip)
        if geom.is_empty or geom.length < 10:
            continue
        from shapely.affinity import translate
        geom = translate(geom, -ox0, -oy0)
        name = e.get("name")
        if isinstance(name, list):
            name = "/".join(map(str, name))
        erows.append({"segment_id": int(len(erows)), "u": int(e["u"]), "v": int(e["v"]),
                      "name": str(name) if name is not None else "", "geometry": geom})
    streets = gpd.GeoDataFrame(erows, crs=None)
    streets.to_file(out_dir / "streets.geojson", driver="GeoJSON")

    meta = {
        "area": a["name"], "crs": str(crs), "origin_utm": [ox0, oy0],
        "center_latlon": [lat0, lon0], "half_size_m": hs,
        "num_buildings": int(len(footprints)), "num_triangles": int(len(bmesh.faces)),
        "height_sources": footprints["height_src"].value_counts().to_dict(),
        "height_stats_m": {k: float(v) for k, v in footprints["height_m"].describe().items()},
        "water_area_m2": float(water.area) if has_water else 0.0,
        "num_street_segments": int(len(streets)),
        "data": ["(c) OpenStreetMap contributors, ODbL", "City of Austin Open Data: Building Footprints Year 2013 (3qcc-8uhz)"],
    }
    save_json(meta, f"{sc['dir']}/scene_meta.json")
    print(meta)


if __name__ == "__main__":
    main()
