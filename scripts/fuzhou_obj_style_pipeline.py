import argparse
import json
import os
import random
import shlex
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import trimesh
from PIL import Image

from mvadapter.pipelines.pipeline_texture import ModProcessConfig, TexturePipeline
from mvadapter.utils.mesh_utils import load_mesh
from scripts.inference_tg2mv_sdxl import prepare_pipeline, run_pipeline


ORTHO6_VIEW_NAMES = ["front", "right", "back", "left", "top", "bottom"]
RENDER_SUMMARY_FILE_NAME = "render_ortho6_views_summary.json"


@dataclass
class BakeRecord:
    mesh_tag: str
    mesh_path: str
    mv_image_path: str
    output_dir: str
    save_name: str
    shaded_model_path: Optional[str]
    status: str
    error: Optional[str] = None


def collect_files(root: str, suffixes: List[str]) -> List[str]:
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"目录不存在: {root}")

    suffix_set = {suffix.lower() for suffix in suffixes}
    return [
        str(path)
        for path in base.rglob("*")
        if path.is_file() and path.suffix.lower() in suffix_set
    ]


def short_name(path: str, max_len: int = 56) -> str:
    name = Path(path).stem
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    if len(name) <= max_len:
        return name
    return name[: max_len - 10] + "_" + name[-9:]


def is_nonempty_mesh(path: str) -> bool:
    try:
        scene = trimesh.load(path, force="mesh", process=False)
        if isinstance(scene, trimesh.Trimesh):
            mesh = scene
        elif isinstance(scene, trimesh.scene.Scene):
            mesh = trimesh.Trimesh()
            for obj in scene.geometry.values():
                mesh = trimesh.util.concatenate([mesh, obj])
        else:
            return False

        return bool(
            getattr(mesh, "vertices", None) is not None
            and getattr(mesh, "faces", None) is not None
            and len(mesh.vertices) > 0
            and len(mesh.faces) > 0
        )
    except Exception:
        return False


def sample_valid_meshes(mesh_files: List[str], num_meshes: int, rng: random.Random) -> List[str]:
    shuffled = list(mesh_files)
    rng.shuffle(shuffled)

    selected = []
    for mesh_path in shuffled:
        if is_nonempty_mesh(mesh_path):
            selected.append(mesh_path)
            if len(selected) >= num_meshes:
                break

    if len(selected) < num_meshes:
        raise ValueError(f"有效 mesh 不足: 需要 {num_meshes}，实际 {len(selected)}")

    return selected


def convert_mesh_to_glb(src_mesh_path: str, dst_glb_path: str) -> None:
    scene = trimesh.load(src_mesh_path, force="mesh", process=False)
    if isinstance(scene, trimesh.Trimesh):
        mesh = scene
    elif isinstance(scene, trimesh.scene.Scene):
        mesh = trimesh.Trimesh()
        for obj in scene.geometry.values():
            mesh = trimesh.util.concatenate([mesh, obj])
    else:
        raise ValueError(f"Unsupported mesh type: {src_mesh_path}")

    mesh.export(dst_glb_path)


def save_manifest(
    run_dir: str,
    args,
    selected_meshes: List[str],
    selected_styles: List[str],
    mesh_tag_to_path: Dict[str, str],
):
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "mesh_root": args.mesh_root,
        "style_root": args.style_root,
        "selected_meshes": selected_meshes,
        "selected_styles": selected_styles,
        "mesh_tag_to_path": mesh_tag_to_path,
        "config": {
            "num_meshes": args.num_meshes,
            "num_styles": args.num_styles,
            "sample_seed": args.sample_seed,
            "base_model": args.base_model,
            "vae_model": args.vae_model,
            "unet_model": args.unet_model,
            "scheduler": args.scheduler,
            "lora_model": args.lora_model,
            "adapter_path": args.adapter_path,
            "ip_adapter_path": args.ip_adapter_path,
            "ip_adapter_subfolder": args.ip_adapter_subfolder,
            "ip_adapter_weight_name": args.ip_adapter_weight_name,
            "ip_adapter_scale": args.ip_adapter_scale,
            "ip_adapter_scale_min": args.ip_adapter_scale_min,
            "ip_adapter_start_ratio": args.ip_adapter_start_ratio,
            "num_views": args.num_views,
            "height": args.height,
            "width": args.width,
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "text": args.text,
            "negative_prompt": args.negative_prompt,
            "uv_size": args.uv_size,
            "render_width": args.render_width,
            "render_height": args.render_height,
            "render_radius": args.render_radius,
        },
    }
    path = os.path.join(run_dir, "manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def prepare_assets(
    run_dir: str,
    selected_meshes: List[str],
    selected_styles: List[str],
):
    selected_mesh_dir = os.path.join(run_dir, "selected_meshes")
    selected_style_dir = os.path.join(run_dir, "selected_styles")
    os.makedirs(selected_mesh_dir, exist_ok=True)
    os.makedirs(selected_style_dir, exist_ok=True)

    mesh_tag_to_path: Dict[str, str] = {}

    for idx, mesh_path in enumerate(selected_meshes, start=1):
        mesh_tag = f"mesh_{idx:02d}_{short_name(mesh_path)}"
        target = os.path.join(selected_mesh_dir, f"{mesh_tag}.glb")
        convert_mesh_to_glb(mesh_path, target)
        mesh_tag_to_path[mesh_tag] = target

    for idx, style_path in enumerate(selected_styles, start=1):
        style_tag = f"style_{idx:02d}_{short_name(style_path)}"
        ext = Path(style_path).suffix.lower() or ".jpg"
        target = os.path.join(selected_style_dir, f"{style_tag}{ext}")
        Image.open(style_path).convert("RGB").save(target)

    return mesh_tag_to_path


def generate_multiviews(
    args,
    run_dir: str,
    mesh_tag_to_path: Dict[str, str],
    selected_styles: List[str],
):
    pipe = prepare_pipeline(
        base_model=args.base_model,
        vae_model=args.vae_model,
        unet_model=args.unet_model,
        lora_model=args.lora_model,
        adapter_path=args.adapter_path,
        scheduler=args.scheduler,
        num_views=args.num_views,
        device=args.device,
        dtype=torch.float16,
        ip_adapter_path=args.ip_adapter_path,
        ip_adapter_subfolder=args.ip_adapter_subfolder,
        ip_adapter_weight_name=args.ip_adapter_weight_name,
        ip_adapter_scale=args.ip_adapter_scale,
    )

    total_jobs = len(mesh_tag_to_path) * len(selected_styles)
    current = 0

    for mesh_tag, mesh_path in mesh_tag_to_path.items():
        mesh_out_dir = os.path.join(run_dir, mesh_tag)
        os.makedirs(mesh_out_dir, exist_ok=True)

        for style_idx, style_path in enumerate(selected_styles, start=1):
            current += 1
            style_tag = f"style_{style_idx:02d}_{short_name(style_path)}"

            images, _, _ = run_pipeline(
                pipe,
                mesh_path=mesh_path,
                num_views=args.num_views,
                text=args.text,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=args.seed,
                negative_prompt=args.negative_prompt,
                lora_scale=args.lora_scale,
                style_image_path=style_path,
                ip_adapter_scale=args.ip_adapter_scale,
                ip_adapter_scale_min=args.ip_adapter_scale_min,
                ip_adapter_start_ratio=args.ip_adapter_start_ratio,
                device=args.device,
            )

            output_path = os.path.join(mesh_out_dir, f"{style_tag}.png")
            grid = Image.new("RGB", (args.width * args.num_views, args.height))
            for i, image in enumerate(images):
                grid.paste(image.resize((args.width, args.height)), (i * args.width, 0))
            grid.save(output_path)

            print(
                f"[generate {current:03d}/{total_jobs:03d}] {output_path}\n"
                f"  mesh: {mesh_path}\n"
                f"  style: {style_path}"
            )


def bake_textures(args, run_dir: str, mesh_tag_to_path: Dict[str, str]):
    bake_root = os.path.join(run_dir, "baked_textures")
    os.makedirs(bake_root, exist_ok=True)

    jobs = []
    for mesh_tag in sorted(mesh_tag_to_path.keys()):
        mesh_dir = Path(run_dir) / mesh_tag
        if not mesh_dir.exists():
            continue
        for style_image in sorted(mesh_dir.glob("style_*.png")):
            jobs.append((mesh_tag, mesh_tag_to_path[mesh_tag], str(style_image)))

    if len(jobs) == 0:
        raise RuntimeError("未找到可烘焙任务（mesh_*/style_*.png）")

    texture_pipe = TexturePipeline(
        upscaler_ckpt_path=args.upscaler_ckpt_path,
        inpaint_ckpt_path=args.inpaint_ckpt_path,
        device=args.device,
    )
    rgb_process_config = ModProcessConfig(view_upscale=True, inpaint_mode="view")

    uv_size_attempts = [args.uv_size]
    if args.uv_size > 2048:
        uv_size_attempts.append(2048)
    if args.uv_size > 1024:
        uv_size_attempts.append(1024)

    records: List[BakeRecord] = []
    for idx, (mesh_tag, mesh_path, mv_path) in enumerate(jobs, start=1):
        mesh_out_dir = os.path.join(bake_root, mesh_tag)
        os.makedirs(mesh_out_dir, exist_ok=True)

        save_name = Path(mv_path).stem
        expected_shaded = os.path.join(mesh_out_dir, f"{save_name}_shaded.glb")
        if args.skip_existing and os.path.exists(expected_shaded):
            records.append(
                BakeRecord(
                    mesh_tag=mesh_tag,
                    mesh_path=mesh_path,
                    mv_image_path=mv_path,
                    output_dir=mesh_out_dir,
                    save_name=save_name,
                    shaded_model_path=expected_shaded,
                    status="skipped_existing",
                )
            )
            print(f"[bake {idx:03d}/{len(jobs):03d}] skipped existing: {expected_shaded}")
            continue

        print(f"[bake {idx:03d}/{len(jobs):03d}] baking {mesh_tag} / {save_name}")
        try:
            out = None
            last_exc = None
            for attempt_idx, uv_size in enumerate(uv_size_attempts, start=1):
                try:
                    out = texture_pipe(
                        mesh_path=mesh_path,
                        save_dir=mesh_out_dir,
                        save_name=save_name,
                        uv_unwarp=args.uv_unwarp,
                        preprocess_mesh=args.preprocess_mesh,
                        uv_size=uv_size,
                        rgb_path=mv_path,
                        rgb_process_config=rgb_process_config,
                        camera_azimuth_deg=[x - 90 for x in [0, 90, 180, 270, 180, 180]],
                    )
                    if attempt_idx > 1:
                        print(f"  -> recovered with uv_size={uv_size}")
                    break
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    retryable_oom = (
                        "cuda error: 2" in msg
                        or "out of memory" in msg
                        or "cuda out of memory" in msg
                    )
                    if attempt_idx < len(uv_size_attempts) and retryable_oom:
                        next_uv = uv_size_attempts[attempt_idx]
                        print(
                            f"  -> retry due to memory issue (uv_size={uv_size}): {exc}; next uv_size={next_uv}"
                        )
                        continue
                    raise last_exc

            shaded_path = out.shaded_model_save_path
            records.append(
                BakeRecord(
                    mesh_tag=mesh_tag,
                    mesh_path=mesh_path,
                    mv_image_path=mv_path,
                    output_dir=mesh_out_dir,
                    save_name=save_name,
                    shaded_model_path=shaded_path,
                    status="ok",
                )
            )
            print(f"  -> saved: {shaded_path}")
        except Exception as exc:
            records.append(
                BakeRecord(
                    mesh_tag=mesh_tag,
                    mesh_path=mesh_path,
                    mv_image_path=mv_path,
                    output_dir=mesh_out_dir,
                    save_name=save_name,
                    shaded_model_path=None,
                    status="failed",
                    error=str(exc),
                )
            )
            print(f"  -> failed: {exc}")

    summary = {
        "run_dir": run_dir,
        "bake_output_root": bake_root,
        "total_jobs": len(records),
        "ok": sum(1 for r in records if r.status == "ok"),
        "failed": sum(1 for r in records if r.status == "failed"),
        "skipped_existing": sum(1 for r in records if r.status == "skipped_existing"),
        "records": [asdict(r) for r in records],
    }

    summary_path = os.path.join(bake_root, "bake_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return bake_root, summary_path


def render_ortho6_views(args, run_dir: str, bake_root: str):
    render_root = os.path.join(run_dir, "rendered_views")
    os.makedirs(render_root, exist_ok=True)

    blender_script = args.blender_render_script
    if not os.path.isabs(blender_script):
        blender_script = os.path.abspath(blender_script)

    common = [
        "--background",
        "--python",
        blender_script,
        "--",
        "--input_dir",
        bake_root,
        "--output_dir",
        render_root,
        "--width",
        str(args.render_width),
        "--height",
        str(args.render_height),
        "--radius",
        str(args.render_radius),
        "--engine",
        args.render_engine,
    ]
    if args.render_env_map:
        common.extend(["--env_map", args.render_env_map])

    if args.render_mode == "docker":
        cmd = [
            "docker",
            "exec",
            args.docker_container,
            args.blender_executable,
            *common,
        ]
    else:
        cmd = [args.blender_executable, *common]

    print("[render] running command:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return render_root


def fix_render_permissions_if_needed(args, render_root: str) -> bool:
    if args.render_mode != "docker":
        return False

    uid = os.getuid()
    gid = os.getgid()
    quoted_render_root = shlex.quote(render_root)
    fix_cmd = [
        "docker",
        "exec",
        args.docker_container,
        "bash",
        "-lc",
        f"chown -R {uid}:{gid} {quoted_render_root}",
    ]

    print(f"[permissions] fixing rendered views owner to {uid}:{gid}")
    try:
        subprocess.run(fix_cmd, check=True)
        return True
    except Exception as exc:
        print(f"[permissions] fix failed: {exc}")
        return False


def copy_final_images(render_root: str, final_output_dir: str):
    final_images = os.path.join(final_output_dir, "final_images")
    os.makedirs(final_images, exist_ok=True)

    copied = 0
    for case_dir in sorted(Path(render_root).iterdir()):
        if not case_dir.is_dir():
            continue
        for view_name in ORTHO6_VIEW_NAMES:
            src = case_dir / f"{view_name}.webp"
            if src.exists():
                shutil.copy2(src, Path(final_images) / f"{case_dir.name}__{view_name}.webp")
                copied += 1

    return final_images, copied


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fuzhou OBJ 全流程：随机抽样 mesh/style、生成多视图、批量烘焙纹理、渲染六个正交视角。"
    )

    parser.add_argument(
        "--mesh_root",
        type=str,
        default="/mnt/gemlab_data_3/huangyiping/Fuzhou/",
    )
    parser.add_argument(
        "--style_root",
        type=str,
        default="/mnt/gemlab_data_3/huangyiping/WikiArt/WikiArt/mnt/",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="/mnt/gemlab_data_3/huangyiping/Fuzhou/output",
    )

    parser.add_argument("--num_meshes", type=int, default=20)
    parser.add_argument("--num_styles", type=int, default=5)
    parser.add_argument("--sample_seed", type=int, default=0)

    parser.add_argument("--base_model", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--vae_model", type=str, default="madebyollin/sdxl-vae-fp16-fix")
    parser.add_argument("--unet_model", type=str, default=None)
    parser.add_argument("--scheduler", type=str, default=None)
    parser.add_argument("--lora_model", type=str, default=None)
    parser.add_argument("--adapter_path", type=str, default="huanngzh/mv-adapter")

    parser.add_argument("--ip_adapter_path", type=str, default="/data/hyp/weight/models")
    parser.add_argument("--ip_adapter_subfolder", type=str, default="sdxl_models")
    parser.add_argument("--ip_adapter_weight_name", type=str, default="ip-adapter_sdxl.bin")
    parser.add_argument("--ip_adapter_scale", type=float, default=1.0)
    parser.add_argument("--ip_adapter_scale_min", type=float, default=0.0)
    parser.add_argument("--ip_adapter_start_ratio", type=float, default=0.0)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_views", type=int, default=6)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="watermark, ugly, deformed, noisy, blurry, low contrast",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="high quality, best quality, detailed, sharp focus, studio lighting",
    )

    parser.add_argument("--uv_size", type=int, default=4096)
    parser.add_argument("--preprocess_mesh", action="store_true")
    parser.add_argument("--uv_unwarp", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument(
        "--upscaler_ckpt_path",
        type=str,
        default="/data/hyp/weight/checkpoints/RealESRGAN_x2plus.pth",
    )
    parser.add_argument(
        "--inpaint_ckpt_path",
        type=str,
        default="/data/hyp/weight/checkpoints/big-lama.pt",
    )

    parser.add_argument("--render_mode", type=str, choices=["docker", "local"], default="docker")
    parser.add_argument("--docker_container", type=str, default="bpyrenderer")
    parser.add_argument("--blender_executable", type=str, default="/opt/blender-4.0.2/blender")
    parser.add_argument(
        "--blender_render_script",
        type=str,
        default=str(Path(__file__).resolve().parent / "blender_render_six_ortho_views.py"),
    )
    parser.add_argument("--render_width", type=int, default=1024)
    parser.add_argument("--render_height", type=int, default=1024)
    parser.add_argument("--render_radius", type=float, default=1.5)
    parser.add_argument("--render_engine", type=str, default="BLENDER_EEVEE")
    parser.add_argument(
        "--render_env_map",
        type=str,
        default="/home/hyp/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    mesh_files = collect_files(args.mesh_root, [".obj", ".glb", ".gltf"])
    style_files = collect_files(args.style_root, [".jpg", ".jpeg", ".png", ".webp"])

    if len(mesh_files) < args.num_meshes:
        raise ValueError(f"mesh 数量不足: 需要 {args.num_meshes}，实际 {len(mesh_files)}")
    if len(style_files) < args.num_styles:
        raise ValueError(f"风格图数量不足: 需要 {args.num_styles}，实际 {len(style_files)}")

    rng = random.Random(args.sample_seed)
    selected_meshes = sample_valid_meshes(mesh_files, args.num_meshes, rng)
    selected_styles = rng.sample(style_files, args.num_styles)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(
        args.output_root,
        f"run_{ts}_m{args.num_meshes}_s{args.num_styles}_ss{args.sample_seed}",
    )
    os.makedirs(run_dir, exist_ok=True)

    mesh_tag_to_path = prepare_assets(run_dir, selected_meshes, selected_styles)
    save_manifest(run_dir, args, selected_meshes, selected_styles, mesh_tag_to_path)

    print("=== Step 1/3: Generate multi-view images ===")
    generate_multiviews(args, run_dir, mesh_tag_to_path, selected_styles)

    print("=== Step 2/3: Bake textures ===")
    bake_root, bake_summary_path = bake_textures(args, run_dir, mesh_tag_to_path)
    print(f"Bake summary: {bake_summary_path}")

    print("=== Step 3/3: Render six orthographic views ===")
    render_root = render_ortho6_views(args, run_dir, bake_root)
    print(f"Rendered directory: {render_root}")

    if args.render_mode == "docker":
        fix_render_permissions_if_needed(args, render_root)

    try:
        final_images_dir, copied_count = copy_final_images(render_root, run_dir)
    except PermissionError as exc:
        if args.render_mode != "docker":
            raise
        print(f"[permissions] copy failed once, retry after fix: {exc}")
        fix_render_permissions_if_needed(args, render_root)
        final_images_dir, copied_count = copy_final_images(render_root, run_dir)
    print(f"Final images copied: {copied_count}")
    print(f"Final images directory: {final_images_dir}")

    final_summary = {
        "run_dir": run_dir,
        "manifest": os.path.join(run_dir, "manifest.json"),
        "bake_summary": bake_summary_path,
        "render_summary": os.path.join(render_root, RENDER_SUMMARY_FILE_NAME),
        "final_images_dir": final_images_dir,
        "output_root": args.output_root,
    }
    final_summary_path = os.path.join(run_dir, "pipeline_summary.json")
    with open(final_summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    print("Pipeline done.")
    print(f"Summary: {final_summary_path}")


if __name__ == "__main__":
    main()
