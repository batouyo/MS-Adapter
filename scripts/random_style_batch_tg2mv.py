import argparse
import json
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import List

import torch
from PIL import Image

from mvadapter.utils.mesh_utils import load_mesh
from scripts.inference_tg2mv_sdxl import prepare_pipeline, run_pipeline


def collect_files(root: str, suffixes: List[str]) -> List[str]:
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"目录不存在: {root}")

    suffix_set = {suffix.lower() for suffix in suffixes}
    files = [
        str(path)
        for path in base.rglob("*")
        if path.is_file() and path.suffix.lower() in suffix_set
    ]
    return files


def short_name(path: str, max_len: int = 48) -> str:
    name = Path(path).stem
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    if len(name) <= max_len:
        return name
    return name[: max_len - 8] + "_" + name[-7:]


def is_nonempty_mesh(path: str) -> bool:
    try:
        mesh = load_mesh(path, rescale=True, device="cpu")
        return bool(mesh.v_pos is not None and mesh.v_pos.shape[0] > 0)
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
        raise ValueError(
            f"有效 mesh 数量不足: 需要 {num_meshes}，实际仅筛出 {len(selected)}"
        )

    return selected


def save_run_manifest(
    output_dir: str,
    selected_meshes: List[str],
    selected_styles: List[str],
    args,
):
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "mesh_root": args.mesh_root,
        "style_root": args.style_root,
        "selected_meshes": selected_meshes,
        "selected_styles": selected_styles,
        "generation_config": {
            "base_model": args.base_model,
            "vae_model": args.vae_model,
            "unet_model": args.unet_model,
            "scheduler": args.scheduler,
            "lora_model": args.lora_model,
            "adapter_path": args.adapter_path,
            "num_views": args.num_views,
            "height": args.height,
            "width": args.width,
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "negative_prompt": args.negative_prompt,
            "seed": args.seed,
            "text": args.text,
            "ip_adapter_path": args.ip_adapter_path,
            "ip_adapter_subfolder": args.ip_adapter_subfolder,
            "ip_adapter_weight_name": args.ip_adapter_weight_name,
            "ip_adapter_scale": args.ip_adapter_scale,
            "ip_adapter_scale_min": args.ip_adapter_scale_min,
            "ip_adapter_start_ratio": args.ip_adapter_start_ratio,
            "sample_seed": args.sample_seed,
        },
    }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "随机抽取 6 个 mesh 和 2 张风格图，"
            "批量生成 TG2MV 的多视角风格化结果。"
        )
    )

    parser.add_argument(
        "--mesh_root",
        type=str,
        default="/mnt/gemlab_data_3/huangyiping/hf-objaverse-v1/glbs/",
    )
    parser.add_argument(
        "--style_root",
        type=str,
        default="/mnt/gemlab_data_3/huangyiping/WikiArt/WikiArt/mnt/",
    )
    parser.add_argument("--num_meshes", type=int, default=6)
    parser.add_argument("--num_styles", type=int, default=2)
    parser.add_argument("--sample_seed", type=int, default=0)

    parser.add_argument(
        "--output_root",
        type=str,
        default="output/random_style_mv",
    )

    parser.add_argument(
        "--base_model", type=str, default="stabilityai/stable-diffusion-xl-base-1.0"
    )
    parser.add_argument(
        "--vae_model", type=str, default="madebyollin/sdxl-vae-fp16-fix"
    )
    parser.add_argument("--unet_model", type=str, default=None)
    parser.add_argument("--scheduler", type=str, default=None)
    parser.add_argument("--lora_model", type=str, default=None)
    parser.add_argument("--adapter_path", type=str, default="huanngzh/mv-adapter")

    parser.add_argument("--ip_adapter_path", type=str, default="/data/hyp/weight/models")
    parser.add_argument("--ip_adapter_subfolder", type=str, default="sdxl_models")
    parser.add_argument(
        "--ip_adapter_weight_name", type=str, default="ip-adapter_sdxl.bin"
    )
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

    return parser.parse_args()


def main():
    args = parse_args()

    if args.num_meshes <= 0:
        raise ValueError("--num_meshes 必须大于 0")
    if args.num_styles <= 0:
        raise ValueError("--num_styles 必须大于 0")

    mesh_files = collect_files(args.mesh_root, [".glb"])
    style_files = collect_files(args.style_root, [".jpg", ".jpeg", ".png", ".webp"])

    if len(mesh_files) < args.num_meshes:
        raise ValueError(
            f"mesh 数量不足: 需要 {args.num_meshes}，实际仅 {len(mesh_files)}"
        )
    if len(style_files) < args.num_styles:
        raise ValueError(
            f"风格图数量不足: 需要 {args.num_styles}，实际仅 {len(style_files)}"
        )

    rng = random.Random(args.sample_seed)
    selected_meshes = sample_valid_meshes(mesh_files, args.num_meshes, rng)
    selected_styles = rng.sample(style_files, args.num_styles)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(
        args.output_root,
        f"run_{ts}_m{args.num_meshes}_s{args.num_styles}_ss{args.sample_seed}",
    )
    os.makedirs(run_dir, exist_ok=True)

    styles_dir = os.path.join(run_dir, "selected_styles")
    os.makedirs(styles_dir, exist_ok=True)
    for idx, style_path in enumerate(selected_styles):
        ext = Path(style_path).suffix.lower() or ".jpg"
        target = os.path.join(styles_dir, f"style_{idx + 1:02d}_{short_name(style_path)}{ext}")
        Image.open(style_path).convert("RGB").save(target)

    meshes_dir = os.path.join(run_dir, "selected_meshes")
    os.makedirs(meshes_dir, exist_ok=True)
    for idx, mesh_path in enumerate(selected_meshes):
        ext = Path(mesh_path).suffix.lower() or ".glb"
        target = os.path.join(meshes_dir, f"mesh_{idx + 1:02d}_{short_name(mesh_path)}{ext}")
        shutil.copy2(mesh_path, target)

    save_run_manifest(run_dir, selected_meshes, selected_styles, args)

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

    total_jobs = len(selected_meshes) * len(selected_styles)
    current = 0

    for mesh_idx, mesh_path in enumerate(selected_meshes):
        mesh_tag = f"mesh_{mesh_idx + 1:02d}_{short_name(mesh_path)}"
        mesh_out_dir = os.path.join(run_dir, mesh_tag)
        os.makedirs(mesh_out_dir, exist_ok=True)

        for style_idx, style_path in enumerate(selected_styles):
            current += 1
            style_tag = f"style_{style_idx + 1:02d}_{short_name(style_path)}"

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
                f"[{current:02d}/{total_jobs:02d}] saved: {output_path}\n"
                f"  mesh: {mesh_path}\n"
                f"  style: {style_path}"
            )

    print("Batch generation done.")
    print(f"Output directory: {run_dir}")


if __name__ == "__main__":
    main()
