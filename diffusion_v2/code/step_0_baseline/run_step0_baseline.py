"""
Step 0: Pull Wan-AI/Wan2.1-T2V-1.3B-Diffusers, run baseline image + video generation
on Apple Silicon MPS using FlowMatchEulerDiscreteScheduler (shift=3.0, float16),
and compute official research-paper baseline evaluation metrics.
"""

import os
import sys
import time
from pathlib import Path
from typing import List

import av
import torch
from PIL import Image
from diffusers import AutoencoderKLWan, WanPipeline, FlowMatchEulerDiscreteScheduler

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.eval_metrics import PaperVideoEvaluator, save_metrics_report


def save_video_mp4_and_gif(frames: List[Image.Image], mp4_path: Path, gif_path: Path, fps: int = 8):
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )
    container = av.open(str(mp4_path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = frames[0].width
    stream.height = frames[0].height
    stream.pix_fmt = "yuv420p"
    for frame in frames:
        av_frame = av.VideoFrame.from_image(frame.convert("RGB"))
        for packet in stream.encode(av_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def main():
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    out_dir = Path("outputs_step0")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[Step 0] Using device: {device}")
    print(f"[Step 0] Loading {model_id} with FlowMatchEulerDiscreteScheduler (shift=3.0, float16)...")

    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.float16)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    pipe.enable_model_cpu_offload(device=device)
    print(f"[Step 0] Pipeline loaded in {time.time() - t0:.1f}s")

    neg_prompt = "blurry, overexposed, static, distorted, low quality, watermark"

    # 1. Baseline 1-Frame Image Check (verifying unified image + video capability)
    img_prompt = "A red sports car parked on a wet city street at sunset, photorealistic, 8k"
    print("\n[Step 0] Generating 1-frame baseline image (480x832)...")
    t_img = time.time()
    img_frames = pipe(
        prompt=img_prompt,
        negative_prompt=neg_prompt,
        height=480,
        width=832,
        num_frames=1,
        num_inference_steps=25,
        guidance_scale=5.0,
        output_type="pil",
        generator=torch.Generator("cpu").manual_seed(42),
    ).frames[0]
    img_path = out_dir / "baseline_image_1frame.png"
    img_frames[0].convert("RGB").save(img_path)
    print(f"[Step 0] Saved 1-frame baseline image in {time.time() - t_img:.1f}s -> {img_path}")

    # 2. Baseline 17-Frame Video Checks + Official Paper Evaluation
    video_prompts = [
        ("car_driving", "A red sports car driving smoothly down a wet city street at sunset, cinematic lighting"),
        ("ocean_waves", "Ocean waves crashing gently onto a sandy beach at golden hour, realistic"),
    ]

    evaluator = PaperVideoEvaluator(device="cpu")
    all_metrics = []

    for idx, (tag, prompt) in enumerate(video_prompts):
        print(f"\n[Step 0] Generating 17-frame baseline video [{idx+1}/{len(video_prompts)}]: {tag} (480x832)")
        t_vid = time.time()
        frames = [
            im.convert("RGB")
            for im in pipe(
                prompt=prompt,
                negative_prompt=neg_prompt,
                height=480,
                width=832,
                num_frames=17,
                num_inference_steps=25,
                guidance_scale=5.0,
                output_type="pil",
                generator=torch.Generator("cpu").manual_seed(42 + idx),
            ).frames[0]
        ]

        mp4_path = out_dir / f"baseline_{tag}.mp4"
        gif_path = out_dir / f"baseline_{tag}.gif"
        save_video_mp4_and_gif(frames, mp4_path, gif_path, fps=8)

        # Save 5-frame preview strip
        picks = [frames[0], frames[4], frames[8], frames[12], frames[-1]]
        strip = Image.new("RGB", (832 * len(picks), 480))
        for i, im in enumerate(picks):
            strip.paste(im, (i * 832, 0))
        strip.save(out_dir / f"baseline_{tag}_strip.png")
        print(f"[Step 0] Saved {len(frames)}-frame video in {time.time() - t_vid:.1f}s -> {mp4_path}")

        metrics = evaluator.evaluate_video(frames, prompt)
        metrics["tag"] = tag
        metrics["generation_time_sec"] = round(time.time() - t_vid, 1)
        all_metrics.append(metrics)
        print(f"[PaperEval] {tag}: {metrics}")

    save_metrics_report(all_metrics, out_dir / "baseline_paper_metrics.json")
    print("\n[Step 0] Baseline generation and official paper evaluation complete!")


if __name__ == "__main__":
    main()
