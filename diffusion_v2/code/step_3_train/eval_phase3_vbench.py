"""
Post-Training Official VBench Evaluation for Phase 3 Wan2.1-T2V-1.3B LoRA Model.

Evaluates the trained LoRA checkpoint on the exact same 6 unmodified official VBench prompts
used in Step 0 Baseline Evaluation (datasets_v2/vbench_eval/VBench_full_info.json),
saves generated .mp4/.gif videos and comparison summary JSON vs Step 0.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline
from peft import PeftModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.eval_metrics import PaperVideoEvaluator, save_metrics_report
from step_0_baseline.run_step0_baseline import save_video_mp4_and_gif

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_dir", type=str, default="checkpoints_phase3/wan_lora_best")
    parser.add_argument("--out_dir", type=str, default="outputs_phase3/vbench_official")
    parser.add_argument("--report_path", type=str, default="outputs_phase3/vbench_official_after.json")
    parser.add_argument("--baseline_path", type=str, default="outputs_step0/vbench_official_eval.json")
    args = parser.parse_args()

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

    lora_path = Path(args.lora_dir)
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 3 Eval] Loading base {MODEL_ID} + LoRA adapter from {lora_path}...")
    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(MODEL_ID, vae=vae, torch_dtype=torch.float16)
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_path))
    pipe.transformer.eval()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    pipe.enable_model_cpu_offload(device="mps")

    neg_prompt = "blurry, overexposed, static, distorted, low quality, watermark"
    evaluator = PaperVideoEvaluator(device="cpu")

    results = []
    for idx, (tag, prompt, dims) in enumerate(picked):
        print(f"\n[{idx+1}/{len(picked)}] Generating VBench prompt ({tag}): '{prompt}'")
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
        print(f"[Phase 3 Eval] {tag}: {metrics}")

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

    comparison = {}
    base_file = Path(args.baseline_path)
    if base_file.exists():
        base_summary = json.load(open(base_file))["summary"]
        for k, after_v in summary.items():
            if k.startswith("mean_") and k in base_summary:
                before_v = base_summary[k]
                comparison[k] = {
                    "step0_baseline": before_v,
                    "phase3_after": after_v,
                    "delta": round(after_v - before_v, 4),
                }

    payload = {
        "lora_checkpoint": str(lora_path),
        "summary": summary,
        "comparison_vs_step0": comparison,
        "per_prompt": results,
    }
    save_metrics_report(payload, Path(args.report_path))
    print("\n=== PHASE 3 VBENCH COMPARISON VS STEP 0 BASELINE ===")
    for k, vals in comparison.items():
        print(f"  {k}: baseline={vals['step0_baseline']} -> after={vals['phase3_after']} (delta={vals['delta']:+.4f})")


if __name__ == "__main__":
    main()
