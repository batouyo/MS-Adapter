import argparse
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


def parse_args():
    parser = argparse.ArgumentParser(description="Render single orthographic view for one GLB")
    parser.add_argument("--input_glb", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument(
        "--env_map",
        type=str,
        default="/home/hyp/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--radius", type=float, default=1.5)
    parser.add_argument("--engine", type=str, default="BLENDER_EEVEE")
    parser.add_argument("--elevation", type=float, default=45.0)
    parser.add_argument("--azimuth", type=float, default=-45.0)
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--env_strength", type=float, default=1.0)
    parser.add_argument("--ortho_scale", type=float, default=1.1)
    parser.add_argument("--normalize_scale", type=float, default=1.0)

    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    return parser.parse_args(argv)


def main():
    args = parse_args()

    output_dir = os.path.dirname(args.output_file)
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

    _, cam_mats, _, _ = get_camera_positions_on_sphere(
        center=(0, 0, 0),
        radius=args.radius,
        elevations=[args.elevation],
        azimuths=[args.azimuth],
    )
    camera = add_camera(cam_mats[0], "ORTHO", add_frame=False)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = float(args.ortho_scale)
    if bpy is not None:
        bpy.context.scene.camera = camera
        print(
            "camera_params:",
            f"name={camera.name}",
            f"type={camera.data.type}",
            f"ortho_scale={camera.data.ortho_scale}",
            f"normalize_scale={args.normalize_scale}",
            f"radius={args.radius}",
            f"elevation={args.elevation}",
            f"azimuth={args.azimuth}",
            f"exposure={args.exposure}",
            f"env_strength={args.env_strength}",
        )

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
    if os.path.exists(raw_render):
        os.replace(raw_render, args.output_file)

    print(f"saved: {args.output_file}")


if __name__ == "__main__":
    main()
