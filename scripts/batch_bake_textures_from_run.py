import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from mvadapter.pipelines.pipeline_texture import ModProcessConfig, TexturePipeline


@dataclass
class BakeRecord:
    mesh_folder: str
    mesh_path: str
    mv_image_path: str
    output_dir: str
    save_name: str
    shaded_model_path: Optional[str]
    status: str
    error: Optional[str] = None


def load_manifest(run_dir: str) -> Dict:
    manifest_path = os.path.join(run_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"未找到 manifest: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_mesh_lookup(run_dir: str) -> Dict[str, str]:
    selected_mesh_dir = os.path.join(run_dir, "selected_meshes")
    lookup: Dict[str, str] = {}
    if not os.path.isdir(selected_mesh_dir):
        return lookup

    for p in Path(selected_mesh_dir).glob("mesh_*.glb"):
        key = p.stem
        lookup[key] = str(p)
    return lookup


def resolve_mesh_path(
    mesh_folder_name: str,
    selected_mesh_lookup: Dict[str, str],
    manifest: Dict,
) -> str:
    if mesh_folder_name in selected_mesh_lookup:
        return selected_mesh_lookup[mesh_folder_name]

    for item in manifest.get("selected_meshes", []):
        stem = Path(item).stem
        if mesh_folder_name.endswith(stem):
            return item

    raise FileNotFoundError(f"无法为 {mesh_folder_name} 找到对应 mesh 路径")


def collect_jobs(run_dir: str, selected_mesh_lookup: Dict[str, str], manifest: Dict):
    jobs = []
    for mesh_dir in sorted(Path(run_dir).glob("mesh_*")):
        if not mesh_dir.is_dir():
            continue
        mesh_folder_name = mesh_dir.name
        mesh_path = resolve_mesh_path(mesh_folder_name, selected_mesh_lookup, manifest)

        style_images = sorted(mesh_dir.glob("style_*.png"))
        for image_path in style_images:
            jobs.append((mesh_folder_name, mesh_path, str(image_path)))
    return jobs


def parse_args():
    parser = argparse.ArgumentParser(
        description="批量将随机生成的多视图图像烘焙回对应 mesh。"
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        required=True,
        help="random_style_mv 的单次 run 目录（包含 manifest.json）",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--uv_size", type=int, default=4096)
    parser.add_argument("--preprocess_mesh", action="store_true")
    parser.add_argument("--uv_unwarp", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--output_subdir",
        type=str,
        default="baked_textures",
        help="在 run_dir 下保存烘焙结果的子目录",
    )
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
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = os.path.abspath(args.run_dir)

    uv_unwarp = args.uv_unwarp

    manifest = load_manifest(run_dir)
    selected_mesh_lookup = build_mesh_lookup(run_dir)
    jobs = collect_jobs(run_dir, selected_mesh_lookup, manifest)

    if len(jobs) == 0:
        raise RuntimeError(f"在 {run_dir} 未找到可烘焙任务（mesh_*/style_*.png）")

    bake_root = os.path.join(run_dir, args.output_subdir)
    os.makedirs(bake_root, exist_ok=True)

    print(f"Run dir: {run_dir}")
    print(f"Jobs: {len(jobs)}")
    print(f"Bake output root: {bake_root}")

    if args.dry_run:
        for idx, (mesh_folder, mesh_path, mv_path) in enumerate(jobs, start=1):
            print(f"[{idx}/{len(jobs)}] mesh={mesh_folder}")
            print(f"  mesh_path: {mesh_path}")
            print(f"  mv_image:  {mv_path}")
        return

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
    for idx, (mesh_folder, mesh_path, mv_path) in enumerate(jobs, start=1):
        mesh_out_dir = os.path.join(bake_root, mesh_folder)
        os.makedirs(mesh_out_dir, exist_ok=True)

        save_name = Path(mv_path).stem
        expected_shaded = os.path.join(mesh_out_dir, f"{save_name}_shaded.glb")

        if args.skip_existing and os.path.exists(expected_shaded):
            records.append(
                BakeRecord(
                    mesh_folder=mesh_folder,
                    mesh_path=mesh_path,
                    mv_image_path=mv_path,
                    output_dir=mesh_out_dir,
                    save_name=save_name,
                    shaded_model_path=expected_shaded,
                    status="skipped_existing",
                )
            )
            print(f"[{idx}/{len(jobs)}] skipped existing: {expected_shaded}")
            continue

        print(f"[{idx}/{len(jobs)}] baking {mesh_folder} / {save_name}")
        try:
            out = None
            last_exc = None
            for attempt_idx, uv_size in enumerate(uv_size_attempts, start=1):
                try:
                    out = texture_pipe(
                        mesh_path=mesh_path,
                        save_dir=mesh_out_dir,
                        save_name=save_name,
                        uv_unwarp=uv_unwarp,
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
                    mesh_folder=mesh_folder,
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
                    mesh_folder=mesh_folder,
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

    print("Baking done.")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
