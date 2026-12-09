"""P2 explainer, photoreal (Blender Cycles): a festival day in downtown Austin, small cells waking and sleeping.

Reuses the P1 photoreal Austin builder (NAIP aerial photo, OSM skyline, glass towers) and adds the P2 network:
14 small cells (glow = state from the Predictive AI on a held-out day), 5 macro masts, crowd-density glow, and a
06:00 -> 03:00 sun / night time-lapse. Captions are added by composite.py.

Run: blender -b -P 10_video/make_clip_real.py -- [--preview | --still F] [--pct 67 --samples 16 --fstep 2]
"""
import json
import math
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / "p1_fr3_austin" / "07_video" / "make_clip_real.py"
src = P1.read_text(encoding="utf-8").rsplit("\nmain()", 1)[0]
G = {"__file__": str(P1), "__name__": "p1clip"}
exec(compile(src, str(P1), "exec"), G)

V = json.load(open(HERE / "video_data.json"))
ARGS = G["ARGS"]
PREVIEW, STILL, FSTEP = G["PREVIEW"], G["STILL"], G["FSTEP"]
T0, T1, N, K = V["T0"], V["T1"], V["N"], V["K"]
OX, OY = V["offset"]


def frame_of(k):
    return T0 + k / (K - 1) * (T1 - T0)


def hour_at(f):
    return 6.0 + max(0.0, min(1.0, (f - T0) / (T1 - T0))) * 21.0


def emis(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.05, 0.05, 0.05, 1)
    b.inputs["Emission Color"].default_value = (*color, 1)
    b.inputs["Emission Strength"].default_value = strength
    return m, b


def crowd_layer(sc):
    h = V["crowd_half"]
    bpy.ops.mesh.primitive_plane_add(size=2 * h, location=(OX, OY, 0.6))
    ob = bpy.context.active_object
    m = bpy.data.materials.new("crowd")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(HERE / "crowd" / "0001.png"))
    img.source = "SEQUENCE"
    tex.image = img
    tex.image_user.frame_duration = N
    tex.image_user.frame_start = 1
    tex.image_user.frame_offset = 0
    tex.image_user.use_auto_refresh = True
    tex.interpolation = "Linear"
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 4.0
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    ob.data.materials.append(m)


STYLE = {0: ((1.0, 0.45, 0.08), 60.0, 6000.0),     # on
         1: ((0.35, 0.55, 1.0), 6.0, 0.0),         # light sleep
         2: ((0.5, 0.5, 0.5), 0.3, 0.0),           # deep sleep
         3: ((1.0, 0.85, 0.3), 25.0, 1500.0)}      # waking


def small_cells(sc):
    pole = G["principled"]("pole", (0.55, 0.56, 0.58), 0.45)
    G["set_interp"]("CONSTANT")
    for i, c in enumerate(V["cells"]):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.3, depth=c["z"], location=(c["x"], c["y"], c["z"] / 2), vertices=10)
        bpy.context.active_object.data.materials.append(pole)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=3.2, location=(c["x"], c["y"], c["z"] + 2.5), segments=20, ring_count=10)
        head = bpy.context.active_object
        m, b = emis(f"cell{i}", (1, 0.45, 0.08), 60)
        head.data.materials.append(m)
        lt = bpy.data.objects.new(f"cell_light{i}", bpy.data.lights.new(f"cl{i}", "POINT"))
        lt.location = (c["x"], c["y"], c["z"] + 6)
        lt.data.color = (1.0, 0.5, 0.15); lt.data.shadow_soft_size = 2.0
        sc.collection.objects.link(lt)
        prev = None
        for k in range(K):
            s = V["state"][k][i]
            if s == prev:
                continue
            col, st, en = STYLE[s]
            f = 1 if k == 0 else int(round(frame_of(k)))
            b.inputs["Emission Color"].default_value = (*col, 1)
            b.inputs["Emission Color"].keyframe_insert("default_value", frame=f)
            b.inputs["Emission Strength"].default_value = st
            b.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)
            lt.data.energy = en
            lt.data.keyframe_insert("energy", frame=f)
            prev = s


def macro_sites(sc):
    mast = G["principled"]("mast2", (0.6, 0.62, 0.66), 0.5)
    red, _ = emis("aviation", (1.0, 0.05, 0.03), 40)
    for s in V["sites"]:
        hgt = max(s["z"] - s["roof"], 3.0) + 2
        bpy.ops.mesh.primitive_cylinder_add(radius=0.6, depth=hgt, location=(s["x"], s["y"], s["roof"] + hgt / 2))
        bpy.context.active_object.data.materials.append(mast)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.6, location=(s["x"], s["y"], s["roof"] + hgt + 1))
        bpy.context.active_object.data.materials.append(red)


def daylight(sc):
    G["set_interp"]("LINEAR")
    sun = bpy.data.objects["sun"]
    wt = sc.world.node_tree
    bg = wt.nodes["Background"]
    sky = [n for n in wt.nodes if n.bl_idname == "ShaderNodeTexSky"][0]
    for f in list(range(1, N + 1, 20)) + [N]:
        h = hour_at(f)
        el = 62 * math.sin(math.pi * (h - 7.5) / 12.3)          # sunrise ~07:30, sunset ~19:50 (March)
        day = max(0.0, min(1.0, (el + 4) / 14))
        az = 100 + 160 * max(0.0, min(1.0, (h - 7.5) / 12.3))
        sun.data.energy = 3.4 * day
        sun.rotation_euler = (math.radians(90 - max(el, 2)), 0, math.radians(az - 180))
        bg.inputs["Strength"].default_value = 0.02 + 0.28 * day
        try:
            sky.sun_elevation = math.radians(max(el, -6)); sky.sun_rotation = math.radians(az)
            sky.keyframe_insert("sun_elevation", frame=f); sky.keyframe_insert("sun_rotation", frame=f)
        except Exception:
            pass
        sc.view_settings.exposure = -1.5 + 2.7 * (1 - day)
        for ob_, p_ in ((sun.data, "energy"), (sun, "rotation_euler"), (bg.inputs["Strength"], "default_value"),
                        (sc.view_settings, "exposure")):
            ob_.keyframe_insert(p_, frame=f)


def camera(sc):
    tgt = bpy.data.objects.new("cam_target", None)
    tgt.location = (OX + 20, OY - 40, 30)
    sc.collection.objects.link(tgt)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 30; cam.data.clip_end = 30000
    sc.collection.objects.link(cam)
    sc.camera = cam
    c = cam.constraints.new("TRACK_TO"); c.target = tgt; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    G["set_interp"]("LINEAR")
    for f in range(1, N + 1, 30):
        t = (f - 1) / (N - 1)
        a = math.radians(-125 + 85 * t)
        r = 1250 - 300 * t
        cam.location = (OX + r * math.cos(a), OY + r * math.sin(a), 640 - 170 * t)
        cam.keyframe_insert("location", frame=f)


def main():
    sc, _ = G["build"]()
    sc.frame_start, sc.frame_end = 1, N
    sc.frame_step = FSTEP
    sc.cycles.samples = 16 if PREVIEW else G["SAMPLES"]
    crowd_layer(sc); small_cells(sc); macro_sites(sc); daylight(sc); camera(sc)
    renders = HERE / "renders"
    renders.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "clip_real.blend"))
    sc.render.image_settings.file_format = "PNG"
    if PREVIEW or STILL:
        for f in ([STILL] if STILL else (60, 420, 760, 1020, 1120)):
            sc.frame_set(f)
            sc.render.filepath = str(renders / f"preview_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.render.filepath = str(renders / "frame_")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)


main()
