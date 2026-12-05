"""
ZeroScope End-to-End Experiment:
  1. Download & evaluate separate baseline model (cerspense/zeroscope_v2_576w) BEFORE transfer learning
     on the 6 unmodified official VBench prompts (datasets_v2/vbench_eval/VBench_full_info.json).
  2. Cache 100 clips (73 train + 27 val) from OpenVid-1M, MSVD, MSR-VTT for zeroscope_v2_576w.
  3. Run 3 epochs of LoRA transfer learning (10% CFG dropout, AdamW lr=1e-4, weight_decay=1e-3,
     ReduceLROnPlateau, deterministic validation MSE).
  4. Evaluate AFTER transfer learning on the exact same 6 official VBench prompts and output a
     3-way comparison table vs. untouched Wan2.1-T2V-1.3B-Diffusers (outputs_step0/vbench_official_eval.json).
"""

import argparse
import functools
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import av
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from PIL import Image
from diffusers import DDPMScheduler, TextToVideoSDPipeline
from peft import LoraConfig, PeftModel, get_peft_model

sys.path.append(str(Path(__file__).resolve().parent.parent))
from step_0_baseline.eval_metrics import PaperVideoEvaluator, save_metrics_report
from step_0_baseline.run_step0_baseline import save_video_mp4_and_gif

BASE_MODEL_ID = "cerspense/zeroscope_v2_576w"
WIDTH = 576
HEIGHT = 320
NUM_FRAMES = 16


def get_official_vbench_prompts() -> List[tuple]:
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
    picked, seen = [], set()
    for t in targets:
        for item in vbench_data:
            p = item["prompt_en"]
            if t in item.get("dimension", []) and p not in seen:
                picked.append((t, p, item.get("dimension", [])))
                seen.add(p)
                break
    return picked


def evaluate_pipeline_vbench(
    pipe: TextToVideoSDPipeline,
    picked: List[tuple],
    evaluator: PaperVideoEvaluator,
    out_dir: Path,
    report_path: Path,
    label: str,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    neg_prompt = "blurry, distorted, low quality, watermark, text"
    results = []
    for idx, (tag, prompt, dims) in enumerate(picked):
        print(f"  [{label}] ({idx+1}/{len(picked)}) '{prompt}'")
        t0 = time.time()
        out = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            height=HEIGHT,
            width=WIDTH,
            num_frames=NUM_FRAMES,
            num_inference_steps=20,
            guidance_scale=7.5,
            generator=torch.Generator("cpu").manual_seed(100 + idx),
        )
        raw_frames = out.frames[0]
        frames = [
            f if isinstance(f, Image.Image) else Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8))
            for f in raw_frames
        ]
        frames = [im.convert("RGB") for im in frames]

        save_video_mp4_and_gif(frames, out_dir / f"vbench_{idx+1}_{tag}.mp4", out_dir / f"vbench_{idx+1}_{tag}.gif", fps=8)
        metrics = evaluator.evaluate_video(frames, prompt)
        metrics["vbench_target_dimension"] = tag
        metrics["vbench_all_dimensions"] = dims
        metrics["generation_time_sec"] = round(time.time() - t0, 1)
        results.append(metrics)

    summary = {
        "model": label,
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
    save_metrics_report(payload, report_path)
    return payload


def load_clip_frames(video_path: str) -> torch.Tensor:
    """Reads 16 evenly spaced frames resized to [F, 3, 320, 576] in [-1, 1]."""
    container = av.open(video_path)
    stream = container.streams.video[0]
    all_frames = [f.to_image().convert("RGB") for f in container.decode(stream)]
    container.close()
    if not all_frames:
        raise RuntimeError(f"Empty video: {video_path}")
    indices = np.linspace(0, len(all_frames) - 1, NUM_FRAMES).astype(int)
    tensors = []
    for idx in indices:
        im = all_frames[idx].resize((WIDTH, HEIGHT), Image.BICUBIC)
        arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0  # [H, W, 3]
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors, dim=0)  # [16, 3, H, W]


def interleave_records(items: List[Dict], limit: int) -> List[Dict]:
    buckets: Dict[str, List[Dict]] = {}
    for r in items:
        buckets.setdefault(r["dataset"], []).append(r)
    out, idx = [], 0
    keys = sorted(buckets.keys())
    while len(out) < limit and any(idx < len(buckets[k]) for k in keys):
        for k in keys:
            if idx < len(buckets[k]) and len(out) < limit:
                out.append(buckets[k][idx])
        idx += 1
    return out


def precache_zeroscope_dataset(pipe: TextToVideoSDPipeline, device: torch.device, train_limit: int = 73, val_limit: int = 27):
    cache_dir = Path("datasets_v2/cache_zeroscope_576w")
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_raw = [json.loads(l) for l in open("datasets_v2/train_manifest.jsonl") if l.strip()]
    val_raw = [json.loads(l) for l in open("datasets_v2/val_manifest.jsonl") if l.strip()]
    train_recs = interleave_records(train_raw, train_limit)
    val_recs = interleave_records(val_raw, val_limit)

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder.to(device).eval()
    vae = pipe.vae.to(device).eval()
    scale = float(vae.config.scaling_factor)

    # Encode null embedding for 10% CFG dropout
    with torch.no_grad():
        null_tok = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
        null_emb = text_encoder(null_tok.input_ids.to(device))[0][0].to(torch.float16).cpu()
        torch.save(null_emb, cache_dir / "null_text_emb.pt")

    def cache_split(recs: List[Dict], split_name: str):
        split_dir = cache_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        t0 = time.time()
        with torch.no_grad():
            for i, rec in enumerate(recs):
                stem = f"{rec['dataset']}__{rec['id']}"
                lat_p = split_dir / f"{stem}__latent.pt"
                txt_p = split_dir / f"{stem}__text.pt"
                if not (lat_p.exists() and txt_p.exists()):
                    vid = load_clip_frames(rec["video_path"]).to(device=device, dtype=vae.dtype)  # [16, 3, H, W]
                    z = vae.encode(vid).latent_dist.mode() * scale  # [16, 4, H/8, W/8]
                    z = z.permute(1, 0, 2, 3).contiguous().to(torch.float16).cpu()  # [4, 16, 40, 72]

                    tok = tokenizer(rec["caption"], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
                    emb = text_encoder(tok.input_ids.to(device))[0][0].to(torch.float16).cpu()

                    torch.save(z, lat_p)
                    torch.save(emb, txt_p)
                saved.append({"latent": str(lat_p), "text": str(txt_p), "dataset": rec["dataset"], "id": rec["id"], "caption": rec["caption"]})
                if (i + 1) % 25 == 0 or (i + 1) == len(recs):
                    print(f"  [Cache {split_name}] {i+1}/{len(recs)} clips ({time.time()-t0:.1f}s)")
        return saved

    train_list = cache_split(train_recs, "train")
    val_list = cache_split(val_recs, "val")
    text_encoder.to("cpu")
    vae.to("cpu")
    if device.type == "mps":
        torch.mps.empty_cache()
    return train_list, val_list, null_emb


def compute_diffusion_loss(unet, scheduler, clean, text_emb, null_emb, cfg_dropout=0.10, det_seed=None):
    device = clean.device
    if cfg_dropout > 0.0 and torch.rand(1).item() < cfg_dropout:
        text_emb = null_emb.unsqueeze(0)

    if det_seed is not None:
        g = torch.Generator("cpu").manual_seed(det_seed)
        noise = torch.randn(clean.shape, generator=g, dtype=torch.float32).to(device=device, dtype=clean.dtype)
        t_val = int(torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=g).item())
        timesteps = torch.tensor([t_val], device=device, dtype=torch.long)
    else:
        noise = torch.randn_like(clean)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (clean.shape[0],), device=device, dtype=torch.long)

    noisy = scheduler.add_noise(clean, noise, timesteps)
    pred = unet(noisy, timesteps, encoder_hidden_states=text_emb, return_dict=False)[0]
    if scheduler.config.prediction_type == "v_prediction":
        target = scheduler.get_velocity(clean, noise, timesteps)
    else:
        target = noise
    return F.mse_loss(pred.float(), target.float())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train_limit", type=int, default=73)
    parser.add_argument("--val_limit", type=int, default=27)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_root = Path("outputs_option_b")
    ckpt_root = Path("checkpoints_option_b")
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    picked = get_official_vbench_prompts()
    evaluator = PaperVideoEvaluator(device="cpu")

    print(f"\n=== [Step 1] Loading Baseline Model: {BASE_MODEL_ID} ===")
    pipe = TextToVideoSDPipeline.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16).to(device)

    print("\n=== [Step 2] Evaluating Baseline BEFORE Transfer Learning (6 Official VBench Prompts) ===")
    before_json = out_root / "baseline_before_vbench.json"
    if before_json.exists():
        print(f"  [Skip] Found existing {before_json}")
        before_payload = json.load(open(before_json))
    else:
        before_payload = evaluate_pipeline_vbench(
            pipe, picked, evaluator, out_root / "vbench_before", before_json, "zeroscope_before"
        )

    print(f"\n=== [Step 3] Caching {args.train_limit} train + {args.val_limit} val clips ===")
    train_list, val_list, null_emb_cpu = precache_zeroscope_dataset(pipe, device, args.train_limit, args.val_limit)
    null_emb = null_emb_cpu.to(device=device, dtype=torch.float16)

    # Free pipeline wrappers, keep UNet + DDPMScheduler for LoRA transfer learning
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    unet = pipe.unet
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()

    print("\n=== [Step 4] Attaching LoRA Adapters & Running 3-Epoch Transfer Learning ===")
    ckpt_fn = functools.partial(cp.checkpoint, use_reentrant=False)
    for m in unet.modules():
        if hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = True
        if hasattr(m, "_gradient_checkpointing_func"):
            m._gradient_checkpointing_func = ckpt_fn
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.0,
        bias="none",
    )
    unet = get_peft_model(unet, lora_cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    unet.to(device)
    unet.print_trainable_parameters()

    trainable = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-3)
    lr_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-6)

    def eval_val():
        unet.eval()
        losses = []
        with torch.no_grad():
            for idx, item in enumerate(val_list):
                clean = torch.load(item["latent"], map_location="cpu").unsqueeze(0).to(device=device, dtype=torch.float16)
                txt = torch.load(item["text"], map_location="cpu").unsqueeze(0).to(device=device, dtype=torch.float16)
                l = compute_diffusion_loss(unet, noise_scheduler, clean, txt, null_emb, cfg_dropout=0.0, det_seed=5000 + idx)
                losses.append(float(l.item()))
        unet.train()
        return float(np.mean(losses))

    best_val = eval_val()
    print(f"  [Epoch 00] baseline val_mse = {best_val:.5f}")
    unet.save_pretrained(str(ckpt_root / "zeroscope_lora_best"))
    history = []

    grad_accum = 4
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        unet.train()
        optimizer.zero_grad(set_to_none=True)
        order = np.random.permutation(len(train_list))
        ep_losses = []

        for step_i, idx in enumerate(order):
            item = train_list[int(idx)]
            clean = torch.load(item["latent"], map_location="cpu").unsqueeze(0).to(device=device, dtype=torch.float16)
            txt = torch.load(item["text"], map_location="cpu").unsqueeze(0).to(device=device, dtype=torch.float16)
            loss = compute_diffusion_loss(unet, noise_scheduler, clean, txt, null_emb, cfg_dropout=0.10)
            (loss / grad_accum).backward()
            ep_losses.append(float(loss.item()))

            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (step_i + 1) % 20 == 0 or (step_i + 1) == len(order):
                print(f"    [Ep {ep:02d}] clip {step_i+1}/{len(order)} | mean_loss={np.mean(ep_losses):.5f} | {time.time()-t_ep:.1f}s")

        val_loss = eval_val()
        lr_sched.step(val_loss)
        tr_loss = float(np.mean(ep_losses))
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            unet.save_pretrained(str(ckpt_root / "zeroscope_lora_best"))

        rec = {
            "epoch": ep,
            "train_mse": round(tr_loss, 5),
            "val_mse": round(val_loss, 5),
            "lr": optimizer.param_groups[0]["lr"],
            "sec": round(time.time() - t_ep, 1),
            "best": improved,
        }
        history.append(rec)
        print(f"  [Epoch {ep:02d}/{args.epochs}] train_mse={tr_loss:.5f} | val_mse={val_loss:.5f} | sec={rec['sec']}s | best={improved}")

    with open(ckpt_root / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    del unet, optimizer
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()

    print("\n=== [Step 5] Evaluating Baseline AFTER Transfer Learning ===")
    pipe_after = TextToVideoSDPipeline.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16).to(device)
    pipe_after.unet = PeftModel.from_pretrained(pipe_after.unet, str(ckpt_root / "zeroscope_lora_best"))
    pipe_after.unet.eval()

    after_payload = evaluate_pipeline_vbench(
        pipe_after, picked, evaluator, out_root / "vbench_after", out_root / "after_transfer_vbench.json", "zeroscope_after_3ep"
    )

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

    save_metrics_report({"comparison": comparison, "history": history}, out_root / "three_way_comparison.json")
    print("\n=== 3-WAY COMPARISON: BASELINE BEFORE -> AFTER 3 EPOCHS -> WAN 2.1 PAPER MODEL ===")
    for k, v in comparison.items():
        print(f"  {k}: before={v['baseline_before']} | after={v['baseline_after_3ep']} ({v['transfer_delta']:+.4f}) | wan2.1={v['wan21_paper_model']}")


if __name__ == "__main__":
    main()
