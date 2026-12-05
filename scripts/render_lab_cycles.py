"""Path-trace the wet-lab USD stage with Blender Cycles (a stand-in for Isaac Sim's RTX renderer).

    pip install bpy            # Blender as a Python module (Python 3.11)
    python scripts/render_lab_cycles.py --stage room.usda --description room.json \
        --camera overview --out overview.png

This exists because Isaac Sim needs an NVIDIA RTX GPU. It loads the *same* USD stage the Arena
environment spawns (room, NVIDIA assets, labware) through Blender's USD importer and renders it
with an unbiased path tracer, so layout, geometry, textures and lighting design can be judged on
any machine. It is not an RTX render: MDL materials are read through their UsdPreviewSurface
fallbacks, and lights and exposure are set here rather than taken from the stage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, help="USD stage to render")
    parser.add_argument("--description", required=True, help="JSON written next to the room by lab_room.py")
    parser.add_argument("--camera", default="overview", help="camera name from the description, or 'x,y,z:x,y,z:focal[:fstop]'")
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--troffer-watts", type=float, default=42.0)
    parser.add_argument("--sky", type=float, default=2.2)
    parser.add_argument("--sun", type=float, default=5.0)
    parser.add_argument("--save-blend", default=None)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    return parser.parse_args(argv)


def configure(scene: bpy.types.Scene, args: argparse.Namespace) -> None:
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = backend
            preferences.get_devices()
            if any(d.type == backend for d in preferences.devices):
                for device in preferences.devices:
                    device.use = device.type == backend
                scene.cycles.device = "GPU"
                break
        except TypeError:
            continue
    cycles = scene.cycles
    cycles.samples = args.samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.015
    cycles.use_denoising = True
    cycles.max_bounces, cycles.diffuse_bounces, cycles.glossy_bounces = 10, 5, 6
    cycles.transmission_bounces, cycles.transparent_max_bounces = 14, 16
    cycles.sample_clamp_indirect = 8.0
    cycles.caustics_reflective = cycles.caustics_refractive = False
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            continue
    scene.view_settings.exposure = args.exposure


def import_stage(path: str) -> None:
    bpy.ops.wm.usd_import(
        filepath=path,
        import_cameras=False,
        import_lights=False,
        import_guide=False,
        import_proxy=False,
        import_render=True,
        set_frame_range=False,
        mtl_name_collision_mode="MAKE_UNIQUE",
    )


def principled(material: bpy.types.Material):
    if not material.use_nodes or material.node_tree is None:
        return None
    return next((n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)


GLASS_WORDS = ("glass", "clear", "transparent", "polystyrene", "lens_clear")


def fix_materials(troffer_strength: float) -> dict:
    """Make the imported preview materials behave under a path tracer."""
    counts = {"glass": 0, "emissive": 0, "total": 0}
    for material in bpy.data.materials:
        shader = principled(material)
        if shader is None:
            continue
        counts["total"] += 1
        name = material.name.lower()
        alpha = shader.inputs["Alpha"]
        see_through = not alpha.is_linked and alpha.default_value < 0.985
        if name.startswith("trofferlens"):
            shader.inputs["Emission Color"].default_value = (1.0, 0.96, 0.90, 1.0)
            shader.inputs["Emission Strength"].default_value = troffer_strength
            counts["emissive"] += 1
        elif name.startswith("flame"):
            shader.inputs["Emission Color"].default_value = (1.0, 0.55, 0.12, 1.0)
            shader.inputs["Emission Strength"].default_value = 18.0
            shader.inputs["Alpha"].default_value = 0.85
            counts["emissive"] += 1
        elif name.startswith("agar"):
            # Molten or set nutrient agar: a clear amber gel.
            alpha.default_value = 1.0
            shader.inputs["Base Color"].default_value = (0.86, 0.60, 0.22, 1.0)
            shader.inputs["Transmission Weight"].default_value = 0.93
            shader.inputs["Roughness"].default_value = 0.04
            shader.inputs["IOR"].default_value = 1.34
            counts["glass"] += 1
        elif see_through or any(word in name for word in GLASS_WORDS):
            # Opacity-blended "glass" in a preview surface becomes real refraction.
            alpha.default_value = 1.0
            for link in list(alpha.links):
                material.node_tree.links.remove(link)
            colour = shader.inputs["Base Color"]
            if not colour.is_linked:
                r, g, b, _ = colour.default_value
                lift = 0.75 if max(r, g, b) > 0.5 else 0.0  # clear glass stays clear; tinted glass keeps its tint
                colour.default_value = (r + (1 - r) * lift, g + (1 - g) * lift, b + (1 - b) * lift, 1.0)
            shader.inputs["Transmission Weight"].default_value = 1.0
            if not shader.inputs["Roughness"].is_linked:
                shader.inputs["Roughness"].default_value = min(shader.inputs["Roughness"].default_value, 0.06)
            shader.inputs["IOR"].default_value = 1.59 if "polystyrene" in name else 1.5
            counts["glass"] += 1
    return counts


def add_lights(description: dict, args: argparse.Namespace) -> None:
    for light in description["lights"]:
        data = bpy.data.lights.new(light["name"], "AREA")
        data.shape = "RECTANGLE"
        data.size, data.size_y = light["size"]
        data.energy = args.troffer_watts
        data.color = (1.0, 0.95, 0.88)
        data.spread = math.radians(160)
        obj = bpy.data.objects.new(light["name"], data)
        obj.location = light["position"]
        bpy.context.scene.collection.objects.link(obj)
    # Daylight through the windows on the -Y wall.
    world = bpy.data.worlds.new("sky")
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.72, 0.84, 1.0, 1.0)
    background.inputs["Strength"].default_value = args.sky
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.angle, sun.color = args.sun, math.radians(1.2), (1.0, 0.93, 0.82)
    sun_obj = bpy.data.objects.new("sun", sun)
    direction = Vector((0.35, 1.0, -0.62)).normalized()  # travelling into the room from the -Y windows
    sun_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(sun_obj)


def add_camera(description: dict, spec: str, args: argparse.Namespace) -> None:
    cameras = {c["name"]: c for c in description["cameras"]}
    if spec in cameras:
        cam = cameras[spec]
    else:
        parts = spec.split(":")
        cam = {"eye": [float(v) for v in parts[0].split(",")], "target": [float(v) for v in parts[1].split(",")], "focal_mm": float(parts[2]), "f_stop": float(parts[3]) if len(parts) > 3 else 0.0}
    data = bpy.data.cameras.new("camera")
    data.sensor_width, data.lens = 36.0, cam["focal_mm"]
    data.clip_start, data.clip_end = 0.02, 100.0
    obj = bpy.data.objects.new("camera", data)
    eye, target = Vector(cam["eye"]), Vector(cam["target"])
    obj.location = eye
    obj.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
    if cam.get("f_stop", 0.0) > 0:
        data.dof.use_dof = True
        data.dof.focus_distance = (target - eye).length
        data.dof.aperture_fstop = cam["f_stop"]
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.scene.camera = obj


def main() -> None:
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure(scene, args)
    description = json.loads(Path(args.description).read_text())
    import_stage(args.stage)
    counts = fix_materials(troffer_strength=6.0)
    add_lights(description, args)
    add_camera(description, args.camera, args)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    print(f"stage: {len(bpy.data.objects)} objects, {len(meshes)} meshes, {sum(len(o.data.polygons) for o in meshes):,} faces, materials {counts}", flush=True)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)
    scene.render.filepath = args.out
    bpy.ops.render.render(write_still=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
