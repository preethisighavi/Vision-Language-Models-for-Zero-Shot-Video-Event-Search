"""
Fresh Re-Evaluation of Option B:
  1. Original baseline cerspense/zeroscope_v2_576w (BEFORE transfer learning)
  2. Fine-tuned cerspense/zeroscope_v2_576w + checkpoints_option_b/zeroscope_lora_best (AFTER transfer learning)
  3. 3-way comparison JSON vs untouched Wan2.1-T2V-1.3B-Diffusers (outputs_step0/vbench_official_eval.json)
"""

import gc
import json
import os
import sys
from pathlib import Path

import torch
from diffusers import TextToVideoSDPipeline
from peft import PeftModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.eval_metrics import PaperVideoEvaluator, save_metrics_report
from step_3_train.run_option_b_experiment import (
    BASE_MODEL_ID,
    evaluate_pipeline_vbench,
    get_official_vbench_prompts,
)


def main():
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_root = Path("outputs_option_b")
    lora_dir = Path("checkpoints_option_b/zeroscope_lora_best")
    if not lora_dir.exists():
        raise FileNotFoundError(f"Missing LoRA checkpoint: {lora_dir}")

    picked = get_official_vbench_prompts()
    evaluator = PaperVideoEvaluator(device="cpu")

    print(f"\n=== [Re-Eval 1/2] Original Baseline: {BASE_MODEL_ID} ===")
    pipe_before = TextToVideoSDPipeline.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16).to(device)
    before_payload = evaluate_pipeline_vbench(
        pipe_before,
        picked,
        evaluator,
        out_root / "reeval_before",
        out_root / "reeval_before_vbench.json",
        "zeroscope_v2_576w_original",
    )
    del pipe_before
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()

    print(f"\n=== [Re-Eval 2/2] Transfer-Learned LoRA: {BASE_MODEL_ID} + {lora_dir} ===")
    pipe_after = TextToVideoSDPipeline.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16).to(device)
    pipe_after.unet = PeftModel.from_pretrained(pipe_after.unet, str(lora_dir))
    pipe_after.unet.eval()
    after_payload = evaluate_pipeline_vbench(
        pipe_after,
        picked,
        evaluator,
        out_root / "reeval_after",
        out_root / "reeval_after_vbench.json",
        "zeroscope_v2_576w_lora_after",
    )
    del pipe_after
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()

    wan_path = Path("outputs_step0/vbench_official_eval.json")
    wan_summary = json.load(open(wan_path))["summary"] if wan_path.exists() else {}

    comparison = {}
    for k in before_payload["summary"]:
        if k.startswith("mean_"):
            b_v = before_payload["summary"][k]
            a_v = after_payload["summary"][k]
            w_v = wan_summary.get(k)
            comparison[k] = {
                "baseline_before": b_v,
                "baseline_after_3ep": a_v,
                "transfer_delta": round(a_v - b_v, 4),
                "wan21_paper_model": w_v,
            }

    save_metrics_report({"comparison": comparison}, out_root / "reeval_three_way_comparison.json")
    print("\n=== FRESH RE-EVALUATION 3-WAY COMPARISON ===")
    for k, v in comparison.items():
        print(f"  {k}: before={v['baseline_before']} | after={v['baseline_after_3ep']} ({v['transfer_delta']:+.4f}) | wan2.1={v['wan21_paper_model']}")


if __name__ == "__main__":
    main()
