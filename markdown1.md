# MV-Adapter 生成流水线操作手册（含参数说明）

本文档面向当前仓库中的实际脚本，覆盖：

1. 多视角生成（TG2MV）
2. 纹理烘焙（Bake）
3. 双视角渲染（front + right45）
4. 一键全流程与分步执行
5. 参数含义与常见问题

---

## 1. 环境与前置条件

### 1.1 基础环境

- 工作目录：`/home/hyp/test/test/MV-Adapter`
- Python 环境：建议使用已验证过的 Conda 环境（如 `mv`）
- 主要依赖：`torch`、`trimesh`、`PIL`、项目自身模块

安装示例：

```bash
cd /home/hyp/test/test/MV-Adapter
pip install -r requirements.txt
```

### 1.2 渲染环境（二选一）

#### A) Docker 渲染（推荐）

- 需要一个真正可执行 Blender 的镜像/容器
- 注意：仅名字叫 `bpyrenderer` 的容器不等于一定包含 `blender` 命令，需先验证

验证示例：

```bash
docker exec <container_name> blender --version
```

#### B) 本地 Blender 渲染

- 例如：`/home/hyp/blender-4.0.2-linux-x64/blender`
- 需要给 Blender 内置 Python 安装依赖（至少 `Pillow`、`imageio`、`imageio-ffmpeg`、`numpy`、`opencv-python-headless`）

安装示例：

```bash
/home/hyp/blender-4.0.2-linux-x64/4.0/python/bin/python3.10 -m pip install \
  Pillow imageio==2.31.2 imageio-ffmpeg==0.4.9 numpy==1.23.5 opencv-python-headless==4.8.0.76
```

---

## 2. 推荐目录约定

```text
<mesh_root>/      # 3D 模型输入（全流程脚本默认 OBJ；分步生成脚本默认 GLB）
<style_root>/     # 风格图输入（jpg/jpeg/png/webp）
<output_root>/    # 每次运行生成一个 run_YYYYMMDD_HHMMSS... 目录
```

---

## 3. 一键全流程（推荐）

脚本：`scripts/fuzhou_obj_style_pipeline.py`

### 3.1 功能

- 从 `mesh_root` 随机抽取 `num_meshes` 个 OBJ
- 从 `style_root` 随机抽取 `num_styles` 张风格图
- 自动将 OBJ 转为 GLB 后进行 TG2MV 生成
- 自动烘焙纹理得到 `*_shaded.glb`
- 自动渲染两视角并汇总到 `final_images`

### 3.2 运行示例（Docker 渲染）

```bash
cd /home/hyp/test/test/MV-Adapter

CUDA_VISIBLE_DEVICES=1 python scripts/fuzhou_obj_style_pipeline.py \
  --mesh_root /home/hyp/test/test/MV-Adapter/test-datasets/mesh \
  --style_root /home/hyp/test/test/MV-Adapter/test-datasets/style \
  --output_root /home/hyp/test/test/MV-Adapter/output/test-datasets-runs \
  --num_meshes 5 \
  --num_styles 8 \
  --sample_seed 0 \
  --render_mode docker \
  --docker_container bpyrenderer \
  --blender_executable /opt/blender-4.0.2/blender
```

### 3.3 运行示例（本地 Blender 渲染）

```bash
cd /home/hyp/test/test/MV-Adapter

CUDA_VISIBLE_DEVICES=1 python scripts/fuzhou_obj_style_pipeline.py \
  --mesh_root /home/hyp/test/test/MV-Adapter/test-datasets/mesh \
  --style_root /home/hyp/test/test/MV-Adapter/test-datasets/style \
  --output_root /home/hyp/test/test/MV-Adapter/output/test-datasets-runs \
  --num_meshes 1 \
  --num_styles 8 \
  --render_mode local \
  --blender_executable /home/hyp/blender-4.0.2-linux-x64/blender
```

### 3.4 输出结构

```text
run_xxx/
  manifest.json
  selected_meshes/
  selected_styles/
  mesh_*/style_*.png              # 多视角拼图输出
  baked_textures/
    bake_summary.json
    mesh_*/style_*_shaded.glb
  rendered_views/
    render_two_views_summary.json
    mesh__style_*_shaded/
      front.webp
      right45.webp
      meta.json
  final_images/
    ...__front.webp
    ...__right45.webp
  pipeline_summary.json
```

---

## 4. 分步执行（可调试）

适用于你需要单独重跑某阶段（例如只烘焙或只渲染）的场景。

### Step 1：多视角生成

脚本：`scripts/random_style_batch_tg2mv.py`

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/random_style_batch_tg2mv.py \
  --mesh_root <glb_mesh_root> \
  --style_root <style_root> \
  --num_meshes 5 \
  --num_styles 8 \
  --sample_seed 0 \
  --output_root output/random_style_mv
```

> 注意：该脚本 mesh 输入是 `.glb`；若你只有 `.obj`，请先转换或使用一键脚本。

### Step 2：批量烘焙

脚本：`scripts/batch_bake_textures_from_run.py`

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/batch_bake_textures_from_run.py \
  --run_dir <run_dir_from_step1> \
  --device cuda \
  --uv_size 4096 \
  --skip_existing
```

### Step 3：两视角渲染（烘焙后 GLB）

脚本：`scripts/blender_render_two_views.py`

```bash
docker exec bpyrenderer /opt/blender-4.0.2/blender --background \
  --python /home/hyp/test/test/MV-Adapter/scripts/blender_render_two_views.py -- \
  --input_dir <run_dir>/baked_textures \
  --output_dir <run_dir>/rendered_views \
  --width 1024 --height 1024 --radius 1.5 --engine BLENDER_EEVEE
```

> 渲染脚本仅匹配 `*_shaded.glb`。

---

## 5. 关键参数总表（按阶段）

以下参数来自实际脚本默认值。

### 5.1 数据抽样与输入输出参数

| 参数 | 默认值 | 含义 | 常见调整建议 |
|---|---|---|---|
| `--mesh_root` | 脚本内置路径 | mesh 数据根目录 | 指向你的 OBJ/GLB 数据集 |
| `--style_root` | 脚本内置路径 | 风格图根目录 | 指向你的 style 图片目录 |
| `--output_root` | 脚本内置路径 | 输出根目录 | 建议放在容量较大的盘 |
| `--num_meshes` | 一键20；分步6 | 每次抽样 mesh 数 | 调大=任务线性增加 |
| `--num_styles` | 一键5；分步2 | 每次抽样风格图数 | 调大=任务线性增加 |
| `--sample_seed` | 0 | 控制抽样可复现 | 固定后可复现实验 |

### 5.2 TG2MV 生成参数

| 参数 | 默认值 | 含义 | 影响 |
|---|---|---|---|
| `--base_model` | `stabilityai/stable-diffusion-xl-base-1.0` | 扩散基座模型 | 决定基础生成质量与风格上限 |
| `--vae_model` | `madebyollin/sdxl-vae-fp16-fix` | VAE 权重 | 影响颜色与细节还原 |
| `--unet_model` | `None` | 自定义 UNet | 需要时覆盖默认 |
| `--scheduler` | `None` | 采样调度器 | 影响速度/质量平衡 |
| `--lora_model` | `None` | LoRA 权重 | 用于特定域增强 |
| `--adapter_path` | `huanngzh/mv-adapter` | MV-Adapter 权重路径 | 多视角一致性核心 |
| `--num_views` | 6 | 生成视角数 | 与后续烘焙视角设定对应 |
| `--height`/`--width` | 768/768 | 单视角输出尺寸 | 越大越慢、越占显存 |
| `--num_inference_steps` | 30 | 采样步数 | 越大通常越细致但更慢 |
| `--guidance_scale` | 7.0 | 文本引导强度 | 过大易失真/过拟合 prompt |
| `--seed` | 0 | 生成随机种子 | 控制可复现 |
| `--text` | 高质量正向词 | 正向提示词 | 控制风格与质量倾向 |
| `--negative_prompt` | 默认负向词 | 负向提示词 | 抑制瑕疵与噪声 |
| `--lora_scale` | 1.0 | LoRA 权重强度 | 仅加载 LoRA 时有效 |

### 5.3 IP-Adapter 参数

| 参数 | 默认值 | 含义 | 影响 |
|---|---|---|---|
| `--ip_adapter_path` | `/data/hyp/weight/models` | IP-Adapter 模型路径 | 需保证路径可访问 |
| `--ip_adapter_subfolder` | `sdxl_models` | 子目录 | 与权重组织方式一致 |
| `--ip_adapter_weight_name` | `ip-adapter_sdxl.bin` | 权重文件名 | 指向正确 bin |
| `--ip_adapter_scale` | 1.0 | 风格图引导强度 | 越大越贴近 style 图 |
| `--ip_adapter_scale_min` | 0.0 | 最小引导强度 | 配合渐变启用 |
| `--ip_adapter_start_ratio` | 0.0 | 引导起始比例 | 控制引导何时开始作用 |

### 5.4 纹理烘焙参数

| 参数 | 默认值 | 含义 | 影响 |
|---|---|---|---|
| `--device` | `cuda` | 烘焙设备 | GPU 更快 |
| `--uv_size` | 4096 | UV 贴图分辨率 | 越大纹理越细但更慢 |
| `--preprocess_mesh` | False | 是否预处理 mesh | 可能改善异常网格 |
| `--uv_unwarp` | False | 是否重展开 UV | 影响贴图布局 |
| `--skip_existing` | False | 跳过已有结果 | 断点续跑推荐开启 |
| `--dry_run` | False | 仅打印任务不执行 | 用于检查任务集 |
| `--output_subdir` | `baked_textures` | 烘焙输出子目录 | 可自定义子目录名 |
| `--upscaler_ckpt_path` | `RealESRGAN_x2plus.pth` 路径 | 视图超分权重 | 影响贴图细节 |
| `--inpaint_ckpt_path` | `big-lama.pt` 路径 | 修补模型权重 | 影响空洞修补质量 |

### 5.5 渲染参数

| 参数 | 默认值 | 含义 | 影响 |
|---|---|---|---|
| `--render_mode` | `docker` | 渲染执行位置 | `docker` 或 `local` |
| `--docker_container` | `bpyrenderer` | Docker 容器名 | 需容器内可执行 Blender |
| `--blender_executable` | `/opt/blender-4.0.2/blender` | Blender 可执行文件 | 本地模式改为本机路径 |
| `--blender_render_script` | `scripts/blender_render_two_views.py` | 渲染脚本路径 | 可替换为自定义脚本 |
| `--render_width`/`--render_height` | 1024/1024 | 渲染分辨率 | 越大越慢 |
| `--render_radius` | 1.5 | 相机球半径 | 影响主体占画面大小 |
| `--render_engine` | `BLENDER_EEVEE` | 渲染引擎 | 可改 Cycles（更慢） |
| `--render_env_map` | studio EXR 路径 | 环境光贴图 | 影响光照风格 |

---

## 6. 产物校验与任务统计

### 6.1 快速检查

```bash
RUN_DIR=<你的run目录>

python - <<'PY' "$RUN_DIR/baked_textures/bake_summary.json"
import json,sys
d=json.load(open(sys.argv[1],'r',encoding='utf-8'))
print('[BAKE]', 'total=',d.get('total_jobs'),'ok=',d.get('ok'),'failed=',d.get('failed'),'skipped=',d.get('skipped_existing'))
PY

python - <<'PY' "$RUN_DIR/rendered_views/render_two_views_summary.json"
import json,sys
d=json.load(open(sys.argv[1],'r',encoding='utf-8'))
print('[RENDER]','ok=',d.get('ok'),'failed=',d.get('failed'))
PY

find "$RUN_DIR/final_images" -type f \( -name '*front.webp' -o -name '*right45.webp' \) | wc -l
```

### 6.2 数量关系

- 理论任务数：`num_meshes × num_styles`
- `baked_textures` 中应接近同数量 `*_shaded.glb`
- `final_images` 应约等于 `2 × 成功渲染任务数`

---

## 7. 常见问题与排查

### 7.1 渲染“卡住”或无输出

常见根因：

1. 容器里没有 `blender`（命令直接失败）
2. 镜像 `Entrypoint` 是 `sleep inf`，传参被吞掉
3. GPU 容器启动失败（如 NVML reset 错误）

建议排查：

```bash
docker exec <container> blender --version
docker image inspect <image> --format 'Entrypoint={{json .Config.Entrypoint}} Cmd={{json .Config.Cmd}}'
nvidia-smi
```

### 7.2 烘焙找不到输入

- 渲染脚本要求输入是 `*_shaded.glb`
- 如果只有 `.obj`，需要先转换为 `.glb`，或用一键脚本自动转换

### 7.3 PermissionError（复制最终图失败）

- Docker 可能写出 root 属主文件，宿主用户无法读写

处理：

```bash
sudo chown -R $(id -u):$(id -g) <run_dir>/rendered_views
```

---

## 8. 单个 OBJ 只做两视角渲染（不走生成/烘焙）

脚本：`scripts/blender_render_two_views_raw_mesh.py`

```bash
/home/hyp/blender-4.0.2-linux-x64/blender --background \
  --python /home/hyp/test/test/MV-Adapter/scripts/blender_render_two_views_raw_mesh.py -- \
  --input_dir /home/hyp/test/test/MV-Adapter/test-datasets/mesh \
  --output_dir /home/hyp/test/test/MV-Adapter/output/raw_obj_views_demo \
  --width 1024 --height 1024 --radius 1.5
```

该脚本支持 `.obj/.glb/.gltf`，并输出：

- `front.webp`
- `right45.webp`
- `meta.json`
- `render_two_views_raw_summary.json`

---

## 9. 建议的稳定运行实践

1. 首次跑大批量前，先用 `num_meshes=1,num_styles=1` 做冒烟测试。
2. 分阶段执行时，烘焙建议加 `--skip_existing`。
3. 固定 `sample_seed` 与 `seed`，便于复现。
4. 渲染前先验证 Blender 可执行与依赖完整。
5. 若使用 Docker，建议在流水线末尾增加权限修复步骤。
