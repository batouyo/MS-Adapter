import argparse
import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw

from mvadapter.utils import make_image_grid
from scripts.inference_tg2mv_sdxl import prepare_pipeline, run_pipeline


@dataclass
class AblationCase:
    name: str
    style_image: Optional[str]
    ip_adapter_scale: float
    ip_adapter_scale_min: float
    ip_adapter_start_ratio: float


def pil_to_float_rgb(image: Image.Image) -> np.ndarray:
    arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    return arr


def rgb_to_hsv_numpy(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    deltac = maxc - minc

    v = maxc
    s = np.where(maxc > 1e-8, deltac / (maxc + 1e-8), 0.0)

    h = np.zeros_like(maxc)
    mask = deltac > 1e-8
    rc = (maxc - r) / (deltac + 1e-8)
    gc = (maxc - g) / (deltac + 1e-8)
    bc = (maxc - b) / (deltac + 1e-8)

    r_is_max = (maxc == r) & mask
    g_is_max = (maxc == g) & mask
    b_is_max = (maxc == b) & mask

    h[r_is_max] = (bc - gc)[r_is_max]
    h[g_is_max] = 2.0 + (rc - bc)[g_is_max]
    h[b_is_max] = 4.0 + (gc - rc)[b_is_max]
    h = (h / 6.0) % 1.0

    hsv = np.stack([h, s, v], axis=-1)
    return hsv


def hs_histogram(rgb: np.ndarray, h_bins: int = 24, s_bins: int = 8) -> np.ndarray:
    hsv = rgb_to_hsv_numpy(rgb)
    h = hsv[..., 0].reshape(-1)
    s = hsv[..., 1].reshape(-1)
    hist, _, _ = np.histogram2d(
        h,
        s,
        bins=[h_bins, s_bins],
        range=[[0.0, 1.0], [0.0, 1.0]],
    )
    hist = hist.astype(np.float32)
    norm = np.linalg.norm(hist)
    if norm > 1e-8:
        hist /= norm
    return hist


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = vec_a.reshape(-1)
    b = vec_b.reshape(-1)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def image_colorfulness(rgb: np.ndarray) -> float:
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_rg = float(np.std(rg))
    std_yb = float(np.std(yb))
    mean_rg = float(np.mean(rg))
    mean_yb = float(np.mean(yb))
    return float(np.sqrt(std_rg**2 + std_yb**2) + 0.3 * np.sqrt(mean_rg**2 + mean_yb**2))


def image_edge_density(rgb: np.ndarray, grad_thresh: float = 0.08) -> float:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = gray[:, 1:] - gray[:, :-1]
    gy[1:, :] = gray[1:, :] - gray[:-1, :]
    mag = np.sqrt(gx**2 + gy**2)
    return float(np.mean(mag > grad_thresh))


def compute_case_metrics(
    images: List[Image.Image], style_image: Optional[Image.Image]
) -> Dict[str, float]:
    rgb_views = [pil_to_float_rgb(image) for image in images]

    luminance_values = [
        float(np.mean(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]))
        for rgb in rgb_views
    ]
    colorfulness_values = [image_colorfulness(rgb) for rgb in rgb_views]
    edge_values = [image_edge_density(rgb) for rgb in rgb_views]

    metrics = {
        "mean_luminance": float(np.mean(luminance_values)),
        "std_luminance_views": float(np.std(luminance_values)),
        "mean_colorfulness": float(np.mean(colorfulness_values)),
        "std_colorfulness_views": float(np.std(colorfulness_values)),
        "mean_edge_density": float(np.mean(edge_values)),
        "std_edge_density_views": float(np.std(edge_values)),
    }

    if style_image is not None:
        style_hist = hs_histogram(pil_to_float_rgb(style_image))
        view_similarities = [
            cosine_similarity(hs_histogram(rgb), style_hist) for rgb in rgb_views
        ]
        metrics["mean_style_hs_similarity"] = float(np.mean(view_similarities))
        metrics["std_style_hs_similarity_views"] = float(np.std(view_similarities))
    else:
        metrics["mean_style_hs_similarity"] = float("nan")
        metrics["std_style_hs_similarity_views"] = float("nan")

    return metrics


def save_metrics_csv(csv_path: str, rows: List[Dict[str, float]]):
    if len(rows) == 0:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_float_list(csv: str) -> List[float]:
    return [float(x.strip()) for x in csv.split(",") if x.strip()]


def add_label(image: Image.Image, text: str, pad: int = 48) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + pad), (255, 255, 255))
    canvas.paste(image, (0, pad))
    drawer = ImageDraw.Draw(canvas)
    drawer.text((12, 12), text, fill=(0, 0, 0))
    return canvas


def build_cases(args) -> List[AblationCase]:
    cases = []
    if args.include_baseline:
        cases.append(
            AblationCase(
                name="baseline_mv_only",
                style_image=None,
                ip_adapter_scale=0.0,
                ip_adapter_scale_min=0.0,
                ip_adapter_start_ratio=1.0,
            )
        )

    scales = parse_float_list(args.scales)
    starts = parse_float_list(args.start_ratios)

    if len(scales) != len(starts):
        raise ValueError(
            f"`--scales` 和 `--start_ratios` 数量必须一致，当前分别是 {len(scales)} 和 {len(starts)}"
        )

    for idx, (scale, start_ratio) in enumerate(zip(scales, starts)):
        cases.append(
            AblationCase(
                name=f"style_s{scale:.2f}_st{start_ratio:.2f}_{idx}",
                style_image=args.style_image,
                ip_adapter_scale=scale,
                ip_adapter_scale_min=args.scale_min,
                ip_adapter_start_ratio=start_ratio,
            )
        )

    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")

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

    parser.add_argument("--mesh", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--style_image", type=str, default=None)

    parser.add_argument("--num_views", type=int, default=6)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="watermark, ugly, deformed, noisy, blurry, low contrast",
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include_baseline", action="store_true")
    parser.add_argument("--scales", type=str, default="0.4,0.7,1.0")
    parser.add_argument("--start_ratios", type=str, default="0.8,0.7,0.5")
    parser.add_argument("--scale_min", type=float, default=0.0)

    parser.add_argument("--save_dir", type=str, default="output/ablation")
    parser.add_argument("--save_prefix", type=str, default="style_ablation")
    parser.add_argument("--save_csv", type=str, default=None)

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    if not args.include_baseline and args.style_image is None:
        raise ValueError("未启用 baseline 时，`--style_image` 必须提供")

    cases = build_cases(args)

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
        ip_adapter_scale=max(parse_float_list(args.scales) + [args.scale_min]),
    )

    row_images = []
    metric_rows = []

    for case in cases:
        effective_style_image_path = case.style_image
        if effective_style_image_path is None and args.style_image is not None:
            effective_style_image_path = args.style_image

        images, _, _ = run_pipeline(
            pipe,
            mesh_path=args.mesh,
            num_views=args.num_views,
            text=args.text,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            negative_prompt=args.negative_prompt,
            lora_scale=args.lora_scale,
            style_image_path=effective_style_image_path,
            ip_adapter_scale=case.ip_adapter_scale,
            ip_adapter_scale_min=case.ip_adapter_scale_min,
            ip_adapter_start_ratio=case.ip_adapter_start_ratio,
            device=args.device,
        )

        style_img_obj = (
            Image.open(case.style_image).convert("RGB")
            if case.style_image is not None
            else None
        )
        case_metrics = compute_case_metrics(images=images, style_image=style_img_obj)

        strip = make_image_grid(images, rows=1)
        label = (
            f"{case.name} | scale={case.ip_adapter_scale:.2f}, "
            f"min={case.ip_adapter_scale_min:.2f}, start={case.ip_adapter_start_ratio:.2f}"
        )
        labeled_strip = add_label(strip, label)
        row_images.append(labeled_strip)

        strip_path = os.path.join(args.save_dir, f"{args.save_prefix}_{case.name}.png")
        labeled_strip.save(strip_path)

        metric_rows.append(
            {
                "case_name": case.name,
                "style_enabled": int(case.style_image is not None),
                "ip_adapter_scale": case.ip_adapter_scale,
                "ip_adapter_scale_min": case.ip_adapter_scale_min,
                "ip_adapter_start_ratio": case.ip_adapter_start_ratio,
                **case_metrics,
                "strip_path": strip_path,
            }
        )

    compare_grid = make_image_grid(row_images, rows=len(row_images))
    compare_path = os.path.join(args.save_dir, f"{args.save_prefix}_compare.png")
    compare_grid.save(compare_path)

    csv_path = (
        args.save_csv
        if args.save_csv is not None
        else os.path.join(args.save_dir, f"{args.save_prefix}_metrics.csv")
    )
    save_metrics_csv(csv_path, metric_rows)

    print("Ablation done.")
    print(f"Saved comparison grid: {compare_path}")
    print(f"Saved metrics csv: {csv_path}")
    for case in cases:
        print(f"- {case.name}")


if __name__ == "__main__":
    main()
