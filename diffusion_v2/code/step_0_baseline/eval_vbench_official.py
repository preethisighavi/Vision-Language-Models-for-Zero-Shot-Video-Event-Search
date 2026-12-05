"""
Official VBench Dataset Evaluation on Wan2.1-T2V-1.3B-Diffusers (Apple Silicon MPS).
Uses unmodified prompts directly from datasets_v2/vbench_eval/VBench_full_info.json.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline, FlowMatchEulerDiscreteScheduler

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.eval_metrics import PaperVideoEvaluator, save_metrics_report
from step_0_baseline.run_step0_baseline import save_video_mp4_and_gif


def main():
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    vbench_json = Path("datasets_v2/vbench_eval/VBench_full_info.json")
    with open(vbench_json, "r", encoding="utf-8") as f:
        vbench_data = json.load(f)

    targets = [
        "subject_consistency",
        "background_consistency",
        "temporal_flickering",
        "aesthetic_quality",
        "color",
        "object_class",
    ]
    picked = []
    seen_prompts = set()
    for t in targets:
        for item in vbench_data:
            p = item["prompt_en"]
            if t in item.get("dimension", []) and p not in seen_prompts:
                picked.append((t, p, item.get("dimension", [])))
                seen_prompts.add(p)
                break

    print(f"[VBench Official Eval] Selected {len(picked)} official prompts from {vbench_json}:")
    for t, p, dims in picked:
        print(f"  - [{t}] '{p}' (dims: {dims})")

    model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    out_dir = Path("outputs_step0/vbench_official")
    out_dir.mkdir(parents=True, exist_ok=True)

    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.float16)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    pipe.enable_model_cpu_offload(device="mps")

    neg_prompt = "blurry, overexposed, static, distorted, low quality, watermark"
    evaluator = PaperVideoEvaluator(device="cpu")

    results = []
    for idx, (tag, prompt, dims) in enumerate(picked):
        print(f"\n[{idx+1}/{len(picked)}] Generating official VBench prompt ({tag}): '{prompt}'")
        t0 = time.time()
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
                generator=torch.Generator("cpu").manual_seed(100 + idx),
            ).frames[0]
        ]

        mp4_p = out_dir / f"vbench_{idx+1}_{tag}.mp4"
        gif_p = out_dir / f"vbench_{idx+1}_{tag}.gif"
        save_video_mp4_and_gif(frames, mp4_p, gif_p, fps=8)

        metrics = evaluator.evaluate_video(frames, prompt)
        metrics["vbench_target_dimension"] = tag
        metrics["vbench_all_dimensions"] = dims
        metrics["generation_time_sec"] = round(time.time() - t0, 1)
        results.append(metrics)
        print(f"[VBench Eval] {tag}: {metrics}")

    # Compute aggregate summary
    summary = {
        "num_official_prompts_evaluated": len(results),
        "mean_subject_consistency_dino": round(float(np.mean([r["vbench_subject_consistency_dino"] for r in results])), 4),
        "mean_background_consistency_clip": round(float(np.mean([r["vbench_background_consistency_clip"] for r in results])), 4),
        "mean_temporal_flickering": round(float(np.mean([r["vbench_temporal_flickering"] for r in results])), 4),
        "mean_dynamic_degree_raft": round(float(np.mean([r["vbench_dynamic_degree_raft"] for r in results])), 4),
        "mean_motion_smoothness_raft": round(float(np.mean([r["vbench_motion_smoothness_raft"] for r in results])), 4),
        "mean_clip_score_hessel": round(float(np.mean([r["clip_score_hessel"] for r in results])), 4),
        "mean_inception_score_salimans": round(float(np.mean([r["inception_score_salimans"] for r in results])), 4),
    }

    payload = {"summary": summary, "per_prompt": results}
    save_metrics_report(payload, Path("outputs_step0/vbench_official_eval.json"))
    print("\n=== OFFICIAL VBENCH AGGREGATE SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
