"""
批量渲染脚本 - 原始 mesh（支持 .obj/.glb/.gltf）两视角：
1) 正面（front）
2) 右侧 45 度（right45）

运行方式（Blender）：
blender --background --python scripts/blender_render_two_views_raw_mesh.py -- \
  --input_dir <mesh_dir> --output_dir <render_output_dir>
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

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
    {"name": "right45", "elevation": 0.0, "azimuth": -45.0, "filename": "right45.webp"},
]


SUPPORTED_EXTS = [".obj", ".glb", ".gltf"]


def parse_args():
    parser = argparse.ArgumentParser(description="批量渲染原始 mesh 的 front + right45 视角")
    parser.add_argument("--input_dir", type=str, required=True, help="包含原始 mesh 的根目录")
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

    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    return parser.parse_args(argv)


def find_mesh_files(input_dir: str):
    files = []
    for ext in SUPPORTED_EXTS:
        files.extend(glob.glob(os.path.join(input_dir, "**", f"*{ext}"), recursive=True))
        files.extend(glob.glob(os.path.join(input_dir, "**", f"*{ext.upper()}"), recursive=True))
    files = sorted(set(files))
    return files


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


def sanitize_name(path: Path) -> str:
    raw = f"{path.parent.name}__{path.stem}" if path.parent.name else path.stem
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    mesh_files = find_mesh_files(args.input_dir)
    if len(mesh_files) == 0:
        raise RuntimeError(f"在 {args.input_dir} 下未找到支持的 mesh 文件（.obj/.glb/.gltf）")

    init_render_engine(args.engine)
    scene_manager = SceneManager()

    summary = {
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "records": [],
        "supported_exts": SUPPORTED_EXTS,
    }

    total = len(mesh_files)
    for idx, mesh_path in enumerate(mesh_files, start=1):
        rel = os.path.relpath(mesh_path, args.input_dir)
        mesh_p = Path(mesh_path)
        save_name = sanitize_name(mesh_p)
        output_subdir = os.path.join(args.output_dir, save_name)
        os.makedirs(output_subdir, exist_ok=True)

        print(f"[{idx}/{total}] rendering two views: {mesh_path}")
        try:
            meta_views = render_views_for_mesh(
                mesh_path=mesh_path,
                output_subdir=output_subdir,
                width=args.width,
                height=args.height,
                radius=args.radius,
                env_map=args.env_map,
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

    summary_path = os.path.join(args.output_dir, "render_two_views_raw_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Two-view raw-mesh rendering done.")
    print(f"Summary: {summary_path}")
    print(f"ok={summary['ok']}, failed={summary['failed']}")


if __name__ == "__main__":
    main()
