"""Preserved Implementation of TF-VTG (ECCV 2024) and Oxford WISE Logic.

This module keeps the previous baseline integration modular and accessible
for comparative evaluations and ablation benchmarks, preserved cleanly aside
without affecting the active Spartan Search v2 engine.
"""

import numpy as np
from app.models.base import SpanPrediction, LocalizeOutput


def tfvtg_iou_1d(candidates: np.ndarray, gt: np.ndarray) -> np.ndarray:
    start, end = candidates[:, 0], candidates[:, 1]
    s, e = gt[0], gt[1]
    inter = np.maximum(0, np.minimum(end, e) - np.maximum(start, s))
    union = np.maximum(end, e) - np.minimum(start, s)
    return inter / np.maximum(union, 1e-12)


def tfvtg_select_proposal(inputs: np.ndarray, gamma: float = 0.6) -> np.ndarray:
    """Consensus ranking via IoU density weighting (from TF-VTG llm_prompting.py)."""
    if len(inputs) == 0:
        return np.array([])
    weights = np.clip(inputs[:, -1], a_min=0, a_max=None)
    proposals = inputs[:, :-1]
    scores = np.zeros_like(weights)
    for j in range(scores.shape[0]):
        iou = tfvtg_iou_1d(proposals, proposals[j])
        scores[j] += ((iou ** gamma) * weights).sum()
    idx = np.argsort(-scores)
    return inputs[idx]


def get_dynamic_scores_tfvtg(scores: np.ndarray, sigma: float = 1.0, ths: float = 0.0005) -> tuple[np.ndarray, np.ndarray]:
    """TF-VTG Dynamic score detection via Gaussian smoothing & gradient inflection."""
    T = len(scores)
    kernel_size = 5
    half = kernel_size // 2
    x = np.arange(-half, half + 1)
    gkernel = np.exp(-x**2 / (2.0 * sigma**2)) / (np.sqrt(2.0 * np.pi) * sigma)
    gkernel /= gkernel.sum()
    gscore = np.convolve(scores, gkernel, mode="same")
    diffres = np.diff(gscore, prepend=gscore[0])

    dynamic_scores = np.zeros(T)
    dynamic_idxs = np.zeros(T)
    f1 = f2 = f3 = 0.0
    d_score = 0.0
    d_idx = 0
    for i in range(T):
        f3 = f2
        f2 = f1
        f1 = diffres[i]
        is_accel = ((3 * f1) > ths) or ((2 * f1 + f2) > ths) or ((f1 + f2 + f3) > ths)
        if is_accel:
            d_score += max(3 * f1, 2 * f1 + f2, f1 + f2 + f3)
        else:
            d_idx = i
            d_score = 0.0
        dynamic_idxs[i] = d_idx
        dynamic_scores[i] = d_score

    return dynamic_idxs, dynamic_scores


def wise_tfvtg_localize(
    features: np.ndarray,
    times: np.ndarray,
    text_emb: np.ndarray,
    sigma: float = 1.0,
    centroid_weight: float = 0.70
) -> LocalizeOutput:
    """Runs combined Oxford WISE background subtraction + TF-VTG multi-scale contrast."""
    if len(features) == 0 or len(times) == 0:
        return LocalizeOutput(spans=[], saliency=None, frame_times=times)

    # 1. Feature normalization
    features = features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-12)
    text_emb = text_emb / np.maximum(np.linalg.norm(text_emb), 1e-12)

    # 2. Oxford WISE centroid subtraction
    if len(features) >= 3:
        video_mean = np.mean(features, axis=0, keepdims=True)
        video_mean = video_mean / np.maximum(np.linalg.norm(video_mean), 1e-12)
        wise_feats = features - centroid_weight * video_mean
        wise_feats = wise_feats / np.maximum(np.linalg.norm(wise_feats, axis=-1, keepdims=True), 1e-12)
        sims = wise_feats @ text_emb
    else:
        sims = features @ text_emb

    # 3. TF-VTG Multi-scale Foreground vs Background Contrast
    T = len(sims)
    step_sec = float(np.median(np.diff(times))) if len(times) > 1 else 5.0
    duration = float(times.max() + step_sec) if len(times) > 0 else 300.0

    spans = []
    if T >= 3:
        masks = (sims > np.percentile(sims, 30)).astype(np.float32)
        dyn_idxs, _ = get_dynamic_scores_tfvtg(sims, sigma=sigma)

        total_fg_sum = float((sims * masks).sum())
        total_fg_num = float(masks.sum())

        proposals = []
        min_k = max(1, int(10.0 / step_sec))
        max_k = min(T, int(60.0 / step_sec))

        for k in range(min_k, max_k + 1):
            for i in range(0, T - k + 1):
                w_sims = sims[i:i+k]
                w_masks = masks[i:i+k]
                inner_sum = float((w_sims * w_masks).sum())
                inner_num = float(w_masks.sum())

                outer_sum = total_fg_sum - inner_sum
                outer_num = max(total_fg_num - inner_num, 1.0)

                inner_avg = inner_sum / max(k, 1)
                outer_avg = outer_sum / outer_num
                contrast_score = inner_avg - outer_avg

                dyn_i = int(dyn_idxs[i])
                start_time = max(0.0, float(times[dyn_i]))
                end_time = min(duration, float(times[min(i + k - 1, T - 1)] + step_sec))
                if end_time > start_time:
                    proposals.append([start_time, end_time, contrast_score])

        if proposals:
            ranked = tfvtg_select_proposal(np.array(proposals))
            spans = [
                SpanPrediction(
                    start=round(float(p[0]), 2),
                    end=round(float(p[1]), 2),
                    score=float(max(0.0, min(1.0, (float(p[2]) + 1.0) / 2.0)))
                )
                for p in ranked[:3]
            ]

    # Saliency curve
    if len(sims) >= 3:
        smooth = np.convolve(sims, np.array([0.2, 0.6, 0.2]), mode="same")
    else:
        smooth = sims
    span_range = float(smooth.max() - smooth.min())
    saliency = (smooth - smooth.min()) / span_range if span_range > 1e-6 else np.ones_like(smooth)

    return LocalizeOutput(spans=spans, saliency=saliency, frame_times=times)
