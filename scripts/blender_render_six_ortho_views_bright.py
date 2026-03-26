import argparse
import json
import os
import sys

sys.path.insert(0, "/home/hyp/bpy-renderer/src")

try:
    import bpy
except Exception:
    bpy = None

from bpyrenderer import SceneManager
from bpyrenderer.camera import add_camera
from bpyrenderer.camera.layout import get_camera_positions_on_sphere
from bpyrenderer.engine import init_render_engine
from bpyrenderer.environment import set_env_map
from bpyrenderer.importer import load_file
from bpyrenderer.render_output import enable_color_output


VIEW_SPECS = [
    {"name": "front", "elevation": 0.0, "azimuth": -90.0, "filename": "front.webp"},
    {"name": "right", "elevation": 0.0, "azimuth": 0.0, "filename": "right.webp"},
    {"name": "back", "elevation": 0.0, "azimuth": 90.0, "filename": "back.webp"},
    {"name": "left", "elevation": 0.0, "azimuth": 180.0, "filename": "left.webp"},
    {"name": "top", "elevation": 90.0, "azimuth": -90.0, "filename": "top.webp"},
    {"name": "bottom", "elevation": -90.0, "azimuth": -90.0, "filename": "bottom.webp"},
]


def add_uniform_fill_lights(light_distance: float, light_energy: float):
    if bpy is None:
        return []

    light_dirs = [
        (light_distance, 0.0, 0.0),
        (-light_distance, 0.0, 0.0),
        (0.0, light_distance, 0.0),
        (0.0, -light_distance, 0.0),
        (0.0, 0.0, light_distance),
        (0.0, 0.0, -light_distance),
    ]

    created_lights = []
    for idx, loc in enumerate(light_dirs):
        light_data = bpy.data.lights.new(name=f"UniformFill_{idx:02d}", type="POINT")
        light_data.energy = float(light_energy)
        light_data.shadow_soft_size = 0.25
        light_obj = bpy.data.objects.new(name=f"UniformFill_{idx:02d}", object_data=light_data)
        light_obj.location = loc
        bpy.context.scene.collection.objects.link(light_obj)
        created_lights.append(light_obj)

    return created_lights


def parse_args():
    parser = argparse.ArgumentParser(description="Render six orthographic views for one GLB")
    parser.add_argument("--input_glb", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--env_map",
        type=str,
        default="/home/hyp/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--radius", type=float, default=1.5)
    parser.add_argument("--engine", type=str, default="BLENDER_EEVEE")
    parser.add_argument("--exposure", type=float, default=1.8)
    parser.add_argument("--env_strength", type=float, default=2.2)
    parser.add_argument("--fill_light_energy", type=float, default=120.0)
    parser.add_argument("--fill_light_distance", type=float, default=3.0)
    parser.add_argument("--ortho_scale", type=float, default=1.1)
    parser.add_argument("--normalize_scale", type=float, default=1.0)

    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    return parser.parse_args(argv)


def main():
    args = parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    init_render_engine(args.engine)
    scene_manager = SceneManager()

    scene_manager.clear(reset_keyframes=True)
    load_file(args.input_glb)
    scene_manager.smooth()
    scene_manager.clear_normal_map()
    scene_manager.set_material_transparency(False)
    scene_manager.set_materials_opaque()
    scene_manager.normalize_scene(float(args.normalize_scale))
    set_env_map(args.env_map)
    if bpy is not None:
        bpy.context.scene.view_settings.exposure = float(args.exposure)
        world = bpy.context.scene.world
        if world is not None and world.use_nodes and world.node_tree is not None:
            bg = world.node_tree.nodes.get("Background")
            if bg is not None and "Strength" in bg.inputs:
                bg.inputs["Strength"].default_value = float(args.env_strength)
        add_uniform_fill_lights(
            light_distance=float(args.fill_light_distance),
            light_energy=float(args.fill_light_energy),
        )

    meta = {
        "input_glb": args.input_glb,
        "output_dir": output_dir,
        "radius": args.radius,
        "ortho_scale": args.ortho_scale,
        "normalize_scale": args.normalize_scale,
        "exposure": args.exposure,
        "env_strength": args.env_strength,
        "fill_light_energy": args.fill_light_energy,
        "fill_light_distance": args.fill_light_distance,
        "views": [],
    }

    for spec in VIEW_SPECS:
        _, cam_mats, _, _ = get_camera_positions_on_sphere(
            center=(0, 0, 0),
            radius=args.radius,
            elevations=[spec["elevation"]],
            azimuths=[spec["azimuth"]],
        )
        camera = add_camera(cam_mats[0], "ORTHO", add_frame=False)
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = float(args.ortho_scale)
        if bpy is not None:
            bpy.context.scene.camera = camera

        enable_color_output(
            args.width,
            args.height,
            output_dir,
            file_format="WEBP",
            mode="IMAGE",
            film_transparent=True,
        )

        scene_manager.render()
        raw_render = os.path.join(output_dir, "render_0000.webp")
        final_render = os.path.join(output_dir, spec["filename"])
        if os.path.exists(raw_render):
            os.replace(raw_render, final_render)

        meta["views"].append(
            {
                "name": spec["name"],
                "file": spec["filename"],
                "elevation": spec["elevation"],
                "azimuth": spec["azimuth"],
            }
        )
        print(f"saved: {final_render}")

    meta_path = os.path.join(output_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"meta: {meta_path}")


if __name__ == "__main__":
    main()
