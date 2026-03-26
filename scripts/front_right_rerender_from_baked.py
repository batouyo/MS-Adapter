import glob
import json
import os
import shutil
import subprocess

run_dir = "/data/hyp/Outputs/obj_style_pipeline/run_20260326_002536_m20_s10_ss20260325"
bake_root = os.path.join(run_dir, "baked_textures")
front_dir = "/data/hyp/Outputs/final/Figures/front"
right_dir = "/data/hyp/Outputs/final/Figures/right"
stage_root = "/home/hyp/test/test/MV-Adapter/output/front_right_stage_20260326_002536"
stage_in = os.path.join(stage_root, "input")
stage_out = os.path.join(stage_root, "output")
script = "/home/hyp/test/test/MV-Adapter/scripts/blender_render_single_ortho_view.py"
container = "bpyrenderer"
blender = "/opt/blender-4.0.2/blender"

os.makedirs(front_dir, exist_ok=True)
os.makedirs(right_dir, exist_ok=True)
os.makedirs(stage_in, exist_ok=True)
os.makedirs(stage_out, exist_ok=True)

shaded = sorted(glob.glob(os.path.join(bake_root, "**", "*_shaded.glb"), recursive=True))
if not shaded:
    raise RuntimeError("no shaded glb found")

items = []
for src in shaded:
    case = os.path.basename(os.path.dirname(src))
    stem = os.path.splitext(os.path.basename(src))[0]
    tag = f"{case}__{stem}"
    dst = os.path.join(stage_in, f"{tag}.glb")
    if not os.path.exists(dst) or os.path.getsize(dst) == 0:
        shutil.copy2(src, dst)
    items.append((tag, dst))

records = []
total = len(items)
for i, (tag, glb) in enumerate(items, 1):
    out_front = os.path.join(stage_out, f"{tag}__front.webp")
    out_right = os.path.join(stage_out, f"{tag}__right.webp")

    if not (os.path.exists(out_front) and os.path.getsize(out_front) > 0):
        cmd = [
            "docker",
            "exec",
            container,
            blender,
            "--background",
            "--python",
            script,
            "--",
            "--input_glb",
            glb,
            "--output_file",
            out_front,
            "--elevation",
            "0",
            "--azimuth",
            "-90",
            "--radius",
            "1.5",
            "--width",
            "1024",
            "--height",
            "1024",
            "--engine",
            "BLENDER_EEVEE",
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0 or not os.path.exists(out_front):
            records.append({"tag": tag, "view": "front", "status": "failed", "code": p.returncode})
            print(f"[{i}/{total}] failed front: {tag}")
            print(p.stdout[-500:])
            continue

    if not (os.path.exists(out_right) and os.path.getsize(out_right) > 0):
        cmd = [
            "docker",
            "exec",
            container,
            blender,
            "--background",
            "--python",
            script,
            "--",
            "--input_glb",
            glb,
            "--output_file",
            out_right,
            "--elevation",
            "0",
            "--azimuth",
            "0",
            "--radius",
            "1.5",
            "--width",
            "1024",
            "--height",
            "1024",
            "--engine",
            "BLENDER_EEVEE",
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0 or not os.path.exists(out_right):
            records.append({"tag": tag, "view": "right", "status": "failed", "code": p.returncode})
            print(f"[{i}/{total}] failed right: {tag}")
            print(p.stdout[-500:])
            continue

    records.append({"tag": tag, "view": "both", "status": "ok"})
    if i % 10 == 0 or i == total:
        print(f"[{i}/{total}] ok")

uid = os.getuid()
gid = os.getgid()
subprocess.run(["docker", "exec", container, "bash", "-lc", f"chown -R {uid}:{gid} {stage_root}"], check=False)

fronts = sorted(glob.glob(os.path.join(stage_out, "*__front.webp")))
rights = sorted(glob.glob(os.path.join(stage_out, "*__right.webp")))
for p in fronts:
    shutil.copy2(p, os.path.join(front_dir, os.path.basename(p)))
for p in rights:
    shutil.copy2(p, os.path.join(right_dir, os.path.basename(p)))

summary = {
    "run_dir": run_dir,
    "source_shaded_glb": len(items),
    "front_count": len(fronts),
    "right_count": len(rights),
    "failed": sum(1 for r in records if r["status"] != "ok"),
    "stage_root": stage_root,
    "front_dir": front_dir,
    "right_dir": right_dir,
}
summary_path = os.path.join(run_dir, "front_right_render_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("SUMMARY", summary_path)
print(summary)
