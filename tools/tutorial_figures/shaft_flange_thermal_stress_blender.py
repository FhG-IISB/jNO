"""Render many PLY surfaces (vertex colours) in ONE Blender process: the batch form of the
render script `BLENDER_RENDER_SCRIPT` (same lights, diffuse material, shadow on a white ground), for the animation frames of the
shaft-and-flange tutorial. Faces are smooth-shaded below a 34 degree angle, so cylinders are round and edges stay sharp.

    blender -b -noaudio -P this.py -- OUT_DIR WIDTH HEIGHT SAMPLES cam=x,y,z target=x,y,z floor=z a.ply b.ply ...

Writes OUT_DIR/<ply stem>.png (RGBA on a transparent film).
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
world = bpy.data.worlds.new("W")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value, bg.inputs[1].default_value = (1, 1, 1, 1), 0.6


def material(attr):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = attr
    sh = nt.nodes.new("ShaderNodeBsdfDiffuse")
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
bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, float(opts["floor"])))
floor = bpy.context.active_object
fm = bpy.data.materials.new("floor")
fm.use_nodes = True
fm.node_tree.nodes.clear()
fo, fd = fm.node_tree.nodes.new("ShaderNodeOutputMaterial"), fm.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
fd.inputs["Color"].default_value = (1, 1, 1, 1)
fm.node_tree.links.new(fd.outputs[0], fo.inputs[0])
floor.data.materials.append(fm)
floor.is_shadow_catcher = True
for name, loc, energy, size in (
    ("key", (4, -3, 6), 700, 4.0),
    ("fill", (-5, -2, 3.5), 200, 5.0),
    ("key2", (4, 5, 6), 350, 4.0),
):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size = energy, size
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

for ply in plys:
    bpy.ops.wm.ply_import(filepath=ply)
    obj = bpy.context.view_layer.objects.active or bpy.context.selected_objects[0]
    bpy.ops.object.shade_smooth_by_angle(angle=0.6)  # smooth curved faces, keep the CAD edges sharp
    obj.data.materials.append(material(obj.data.color_attributes[0].name))
    sc.render.filepath = str(Path(out) / (Path(ply).stem + ".png"))
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj, do_unlink=True)
