"""Render PLY scenes (vertex colours with alpha) in ONE Blender process: the batch form of the
render script `BLENDER_RENDER_SCRIPT` (same lights, soft shadows), for the stills and the animation frames of the pulsatile aneurysm
tutorial.

    blender -b -noaudio -P this.py -- OUT_DIR WIDTH HEIGHT SAMPLES cam=x,y,z target=x,y,z lens=mm [scale=S] a__flat.ply a__lit.ply ...

A scene is every file named `<scene>__<kind>.ply`; it is written to OUT_DIR/<scene>.png (RGBA, transparent film).
Kind `lit`: a diffuse surface in the vertex colour, lit and shadowed (alpha makes it translucent). Kind `flat`: the
vertex colour as it is (emission), so a colour bar reads exactly; used for the data slice and the streamlines.
"""

import sys
from pathlib import Path

import bpy

out, W, H, SAMPLES, *rest = sys.argv[sys.argv.index("--") + 1 :]
opts = {a.split("=")[0]: a.split("=")[1] for a in rest if "=" in a}
plys = [a for a in rest if "=" not in a]
vec = lambda s: tuple(float(v) for v in s.split(","))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine, sc.cycles.device = "CYCLES", "CPU"
sc.cycles.samples, sc.cycles.use_denoising = int(SAMPLES), True
sc.render.resolution_x, sc.render.resolution_y = int(W), int(H)
sc.view_settings.view_transform = "Standard"
sc.render.film_transparent = True
sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 6, 16
world = bpy.data.worlds.new("W")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value, bg.inputs[1].default_value = (1, 1, 1, 1), 0.6


def material(attr, flat):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = attr
    sh = nt.nodes.new("ShaderNodeEmission" if flat else "ShaderNodeBsdfDiffuse")
    nt.links.new(at.outputs["Color"], sh.inputs["Color"])
    tr, mx = nt.nodes.new("ShaderNodeBsdfTransparent"), nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(at.outputs["Alpha"], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(sh.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], o.inputs[0])
    return m


tgt = bpy.data.objects.new("T", None)
tgt.location = vec(opts["target"])
sc.collection.objects.link(tgt)
S = float(opts.get("scale", 1.0))
for name, loc, energy, size in (
    ("key", (4, -3, 6), 700, 4.0),
    ("fill", (-5, -2, 3.5), 200, 5.0),
    ("key2", (4, 5, 6), 350, 4.0),
):
    loc = tuple(S * a for a in loc)
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size = energy * S * S, size * S
    lo = bpy.data.objects.new(name, ld)
    lo.location = tuple(a + b for a, b in zip(loc, vec(opts["target"])))
    sc.collection.objects.link(lo)
    c = lo.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
cam = bpy.data.cameras.new("C")
cam.lens = float(opts.get("lens", 55))
co = bpy.data.objects.new("C", cam)
co.location = vec(opts["cam"])
sc.collection.objects.link(co)
sc.camera = co
c = co.constraints.new("TRACK_TO")
c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"

scenes = {}
for ply in plys:
    scene, kind = Path(ply).stem.split("__")
    scenes.setdefault(scene, []).append((ply, kind))
for scene, parts in scenes.items():
    objs = []
    for ply, kind in parts:
        bpy.ops.wm.ply_import(filepath=ply)
        obj = bpy.context.view_layer.objects.active or bpy.context.selected_objects[0]
        bpy.ops.object.shade_smooth()
        obj.data.materials.append(material(obj.data.color_attributes[0].name, kind == "flat"))
        objs.append(obj)
    sc.render.filepath = str(Path(out) / f"{scene}.png")
    bpy.ops.render.render(write_still=True)
    for obj in objs:
        bpy.data.objects.remove(obj, do_unlink=True)
