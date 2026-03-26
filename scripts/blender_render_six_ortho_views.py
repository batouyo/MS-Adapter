"""
批量渲染脚本 - 为每个烘焙后的 mesh 渲染六个正交视角：
1) front
2) right
3) back
4) left
5) top
6) bottom

运行方式（Blender）：
blender --background --python scripts/blender_render_six_ortho_views.py -- \
  --input_dir <baked_textures_dir> --output_dir <render_output_dir>
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    import bpy
except Exception:
    bpy = None

sys.path.insert(0, "/home/hyp/bpy-renderer/src")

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


def parse_args():
    parser = argparse.ArgumentParser(description="批量渲染 6 个正交视角")
    parser.add_argument("--input_dir", type=str, required=True, help="包含 *_shaded.glb 的根目录")
    parser.add_argument("--output_dir", type=str, required=True, help="渲染输出目录")
    parser.add_argument(
        "--env_map",
        type=str,
        default="/home/hyp/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--radius", type=float, default=1.5)
    parser.add_argument("--engine", type=str, default="BLENDER_EEVEE")
    parser.add_argument("--exposure", type=float, default=0.0, help="Blender view exposure adjustment")

    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    return parser.parse_args(argv)


def find_shaded_glbs(input_dir: str):
    pattern = os.path.join(input_dir, "**", "*_shaded.glb")
    return sorted(glob.glob(pattern, recursive=True))


def build_camera_matrix(radius: float, elevation: float, azimuth: float):
    _, cam_mats, elevations, azimuths = get_camera_positions_on_sphere(
        center=(0, 0, 0),
        radius=radius,
        elevations=[elevation],
        azimuths=[azimuth],
    )
    return cam_mats[0], float(elevations[0]), float(azimuths[0])


def render_views_for_mesh(
    mesh_path: str,
    output_subdir: str,
    width: int,
    height: int,
    radius: float,
    env_map: str,
    exposure: float,
    scene_manager: SceneManager,
):
    scene_manager.clear(reset_keyframes=True)
    load_file(mesh_path)

    scene_manager.smooth()
    scene_manager.clear_normal_map()
    scene_manager.set_material_transparency(False)
    scene_manager.set_materials_opaque()
    scene_manager.normalize_scene(1.0)

    set_env_map(env_map)
    if bpy is not None:
        bpy.context.scene.view_settings.exposure = float(exposure)

    meta_views = []
    for spec in VIEW_SPECS:
        cam_mat, elev, azim = build_camera_matrix(
            radius=radius,
            elevation=spec["elevation"],
            azimuth=spec["azimuth"],
        )
        camera = add_camera(cam_mat, "ORTHO", add_frame=False)

        enable_color_output(
            width,
            height,
            output_subdir,
            file_format="WEBP",
            mode="IMAGE",
            film_transparent=True,
        )

        scene_manager.render()

        raw_render = os.path.join(output_subdir, "render_0000.webp")
        final_render = os.path.join(output_subdir, spec["filename"])
        if os.path.exists(raw_render):
            os.replace(raw_render, final_render)

        meta_views.append(
            {
                "view_name": spec["name"],
                "file": spec["filename"],
                "projection_type": camera.data.type,
                "ortho_scale": float(camera.data.ortho_scale),
                "camera_angle_x": float(camera.data.angle_x),
                "elevation": elev,
                "azimuth": azim,
                "transform_matrix": np.asarray(cam_mat).tolist(),
            }
        )

    return meta_views


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    mesh_files = find_shaded_glbs(args.input_dir)
    if len(mesh_files) == 0:
        raise RuntimeError(f"在 {args.input_dir} 下未找到 *_shaded.glb")

    init_render_engine(args.engine)
    scene_manager = SceneManager()

    summary = {
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "records": [],
    }

    total = len(mesh_files)
    for idx, mesh_path in enumerate(mesh_files, start=1):
        rel = os.path.relpath(mesh_path, args.input_dir)
        stem = Path(mesh_path).stem
        parent_name = Path(mesh_path).parent.name
        save_name = f"{parent_name}__{stem}"
        output_subdir = os.path.join(args.output_dir, save_name)
        os.makedirs(output_subdir, exist_ok=True)

        print(f"[{idx}/{total}] rendering six orthographic views: {mesh_path}")
        try:
            meta_views = render_views_for_mesh(
                mesh_path=mesh_path,
                output_subdir=output_subdir,
                width=args.width,
                height=args.height,
                radius=args.radius,
                env_map=args.env_map,
                exposure=args.exposure,
                scene_manager=scene_manager,
            )

            meta = {
                "mesh_path": mesh_path,
                "relative_mesh_path": rel,
                "views": meta_views,
            }
            with open(os.path.join(output_subdir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

            summary["records"].append(
                {
                    "mesh_path": mesh_path,
                    "relative_mesh_path": rel,
                    "output_subdir": output_subdir,
                    "status": "ok",
                }
            )
        except Exception as exc:
            summary["records"].append(
                {
                    "mesh_path": mesh_path,
                    "relative_mesh_path": rel,
                    "output_subdir": output_subdir,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            print(f"  -> failed: {exc}")

    summary["ok"] = sum(1 for r in summary["records"] if r["status"] == "ok")
    summary["failed"] = sum(1 for r in summary["records"] if r["status"] == "failed")

    summary_path = os.path.join(args.output_dir, "render_ortho6_views_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Six-view orthographic rendering done.")
    print(f"Summary: {summary_path}")
    print(f"ok={summary['ok']}, failed={summary['failed']}")


if __name__ == "__main__":
    main()
