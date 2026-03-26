import argparse

import torch
from diffusers import AutoencoderKL, DDPMScheduler, LCMScheduler, UNet2DConditionModel
from PIL import Image

from mvadapter.models.attention_processor import DecoupledMVRowColSelfAttnProcessor2_0
from mvadapter.pipelines.pipeline_mvadapter_t2mv_sdxl import MVAdapterT2MVSDXLPipeline
from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
from mvadapter.utils import get_orthogonal_camera, make_image_grid, tensor_to_image
from mvadapter.utils.mesh_utils import NVDiffRastContextWrapper, load_mesh, render


def prepare_pipeline(
    base_model,
    vae_model,
    unet_model,
    lora_model,
    adapter_path,
    scheduler,
    num_views,
    device,
    dtype,
    ip_adapter_path=None,
    ip_adapter_subfolder="sdxl_models",
    ip_adapter_weight_name="ip-adapter_sdxl.bin",
    ip_adapter_scale=0.7,
):
    # Load vae and unet if provided
    pipe_kwargs = {}
    if vae_model is not None:
        pipe_kwargs["vae"] = AutoencoderKL.from_pretrained(vae_model)
    if unet_model is not None:
        pipe_kwargs["unet"] = UNet2DConditionModel.from_pretrained(unet_model)

    # Prepare pipeline
    pipe: MVAdapterT2MVSDXLPipeline
    pipe = MVAdapterT2MVSDXLPipeline.from_pretrained(base_model, **pipe_kwargs)

    # Load scheduler if provided
    scheduler_class = None
    if scheduler == "ddpm":
        scheduler_class = DDPMScheduler
    elif scheduler == "lcm":
        scheduler_class = LCMScheduler

    pipe.scheduler = ShiftSNRScheduler.from_scheduler(
        pipe.scheduler,
        shift_mode="interpolated",
        shift_scale=8.0,
        scheduler_class=scheduler_class,
    )

    if ip_adapter_path is not None:
        if not hasattr(pipe, "load_ip_adapter"):
            raise RuntimeError("Current diffusers version does not support IP-Adapter API")
        pipe.load_ip_adapter(
            ip_adapter_path,
            subfolder=ip_adapter_subfolder,
            weight_name=ip_adapter_weight_name,
        )
        pipe.set_ip_adapter_scale(ip_adapter_scale)

    use_custom_cross_attn = ip_adapter_path is None
    pipe.init_custom_adapter(
        num_views=num_views,
        self_attn_processor=DecoupledMVRowColSelfAttnProcessor2_0,
        custom_cross_attn=use_custom_cross_attn,
    )
    pipe.load_custom_adapter(
        adapter_path, weight_name="mvadapter_tg2mv_sdxl.safetensors"
    )

    pipe.to(device=device, dtype=dtype)
    pipe.cond_encoder.to(device=device, dtype=dtype)

    # load lora if provided
    if lora_model is not None:
        model_, name_ = lora_model.rsplit("/", 1)
        pipe.load_lora_weights(model_, weight_name=name_)

    # vae slicing for lower memory usage
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    else:
        pipe.enable_vae_slicing()

    return pipe


def get_ip_adapter_schedule_callback(
    total_steps,
    start_ratio=0.7,
    min_scale=0.0,
    max_scale=0.7,
):
    def _callback(pipe, step, timestep, callback_kwargs):
        progress = float(step + 1) / max(float(total_steps), 1.0)
        if progress < start_ratio:
            current_scale = min_scale
        else:
            alpha = (progress - start_ratio) / max(1.0 - start_ratio, 1e-6)
            current_scale = min_scale + alpha * (max_scale - min_scale)
        pipe.set_ip_adapter_scale(float(current_scale))
        return callback_kwargs

    return _callback


def run_pipeline(
    pipe,
    mesh_path,
    num_views,
    text,
    height,
    width,
    num_inference_steps,
    guidance_scale,
    seed,
    negative_prompt,
    lora_scale=1.0,
    style_image_path=None,
    ip_adapter_scale=0.7,
    ip_adapter_scale_min=0.0,
    ip_adapter_start_ratio=0.7,
    mesh_default_uv_size=1024,
    device="cuda",
):
    # Prepare cameras
    cameras = get_orthogonal_camera(
        elevation_deg=[0, 0, 0, 0, 89.99, -89.99],
        distance=[1.8] * num_views,
        left=-0.55,
        right=0.55,
        bottom=-0.55,
        top=0.55,
        azimuth_deg=[x - 90 for x in [0, 90, 180, 270, 180, 180]],
        device=device,
    )
    ctx = NVDiffRastContextWrapper(device=device)

    mesh = load_mesh(
        mesh_path,
        rescale=True,
        default_uv_size=mesh_default_uv_size,
        device=device,
    )
    render_out = render(
        ctx,
        mesh,
        cameras,
        height=height,
        width=width,
        render_attr=False,
        normal_background=0.0,
    )
    pos_images = tensor_to_image((render_out.pos + 0.5).clamp(0, 1), batched=True)
    normal_images = tensor_to_image(
        (render_out.normal / 2 + 0.5).clamp(0, 1), batched=True
    )
    control_images = (
        torch.cat(
            [
                (render_out.pos + 0.5).clamp(0, 1),
                (render_out.normal / 2 + 0.5).clamp(0, 1),
            ],
            dim=-1,
        )
        .permute(0, 3, 1, 2)
        .to(device)
    )

    pipe_kwargs = {}
    if seed != -1:
        pipe_kwargs["generator"] = torch.Generator(device=device).manual_seed(seed)

    style_image = None
    if style_image_path is not None:
        style_image = Image.open(style_image_path).convert("RGB")
        pipe.set_ip_adapter_scale(ip_adapter_scale_min)
        pipe_kwargs["callback_on_step_end"] = get_ip_adapter_schedule_callback(
            total_steps=num_inference_steps,
            start_ratio=ip_adapter_start_ratio,
            min_scale=ip_adapter_scale_min,
            max_scale=ip_adapter_scale,
        )
        pipe_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

    images = pipe(
        text,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        num_images_per_prompt=num_views,
        control_image=control_images,
        control_conditioning_scale=1.0,
        negative_prompt=negative_prompt,
        ip_adapter_image=style_image,
        cross_attention_kwargs={"scale": lora_scale},
        **pipe_kwargs,
    ).images

    return images, pos_images, normal_images


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Models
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
    parser.add_argument("--num_views", type=int, default=6)
    parser.add_argument("--ip_adapter_path", type=str, default=None)
    parser.add_argument("--ip_adapter_subfolder", type=str, default="sdxl_models")
    parser.add_argument(
        "--ip_adapter_weight_name", type=str, default="ip-adapter_sdxl.bin"
    )
    parser.add_argument("--ip_adapter_scale", type=float, default=0.7)
    parser.add_argument("--ip_adapter_scale_min", type=float, default=0.0)
    parser.add_argument("--ip_adapter_start_ratio", type=float, default=0.7)
    # Device
    parser.add_argument("--device", type=str, default="cuda")
    # Inference
    parser.add_argument("--mesh", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--style_image", type=str, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="watermark, ugly, deformed, noisy, blurry, low contrast",
    )
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--output", type=str, default="output.png")
    args = parser.parse_args()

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
    images, pos_images, normal_images = run_pipeline(
        pipe,
        mesh_path=args.mesh,
        num_views=args.num_views,
        text=args.text,
        height=768,
        width=768,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        negative_prompt=args.negative_prompt,
        lora_scale=args.lora_scale,
        style_image_path=args.style_image,
        ip_adapter_scale=args.ip_adapter_scale,
        ip_adapter_scale_min=args.ip_adapter_scale_min,
        ip_adapter_start_ratio=args.ip_adapter_start_ratio,
        device=args.device,
    )
    make_image_grid(images, rows=1).save(args.output)
    make_image_grid(pos_images, rows=1).save(args.output.rsplit(".", 1)[0] + "_pos.png")
    make_image_grid(normal_images, rows=1).save(
        args.output.rsplit(".", 1)[0] + "_nor.png"
    )
