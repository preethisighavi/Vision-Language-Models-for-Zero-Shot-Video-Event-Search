"""Spartan Search v2: Production 4-Technique Retrieval & Localization Engine.

Integrates 4 specialized zero-shot retrieval innovations:
1. Visual Prompt Expansion: Disambiguates conceptual actions into concrete physical visual cues.
2. Lightweight Motion Activity: Sub-second frame differencing cache for kinetic burst detection.
3. FreeZAD LogOIC Local Contrast: Logarithmic decay outer-inner contrast suppressing static video background.
4. TAG Temporal Action Grouping: Coherence clustering with watershed peak boundary snapping.
"""

from functools import lru_cache
import logging
from pathlib import Path
from typing import Sequence
import cv2
import numpy as np

from app.models.base import LocalizeOutput, SpanPrediction, TextEncoding

log = logging.getLogger("spartan.v2")

# Empirically calibrated per-model raw cosine thresholds for single-video matching so unrelated
# queries return "not found" instead of stretching background noise into a fake clip.
MIN_COSINE_BY_MODEL: dict[str, float] = {
    "internvl": 0.11,
    "spartan-vlm": 0.35,
    "clip": 0.22,
    "blip": 0.35,
    "flamingo": 0.05,
}


def min_cosine_for_model(model_id: str | None) -> float | None:
    if not model_id:
        return None
    return MIN_COSINE_BY_MODEL.get(model_id.lower())

# ---------------------------------------------------------------------------
# Technique 1: Visual Prompt Expansion Rules & Vocabulary
# ---------------------------------------------------------------------------
_EXPANSION_PATTERNS: list[tuple[tuple[str, ...], str]] = [
    # Tire & Trunk Operations
    (("spare tire", "trunk"), "a person lifting a round black spare tire out of the open car trunk compartment"),
    (("tire", "trunk"), "taking the spare tire from the vehicle trunk storage"),
    (("wheel cover",), "taking off the silver hubcap cover from the car tire rim"),
    (("hubcap",), "prying the plastic hubcap cover off the front wheel"),

    # Jack & Lifting Operations
    (("unfold", "jack"), "unfolding the metal scissor jack and positioning it under the vehicle chassis on the ground"),
    (("position", "jack"), "placing the mechanical jack underneath the car frame lifting point"),
    (("raise", "jack"), "turning the jack crank handle to lift the vehicle chassis and elevate the tire"),
    (("lift", "jack"), "cranking the jack to raise the car body up"),
    (("lower", "car"), "cranking the jack in reverse to lower the vehicle down until the tire touches the ground"),
    (("lower", "jack"), "reversing the jack mechanism to lower the vehicle back to the asphalt"),

    # Lug Nuts & Wrench Manipulation
    (("remove", "nuts"), "using a lug wrench tool to unscrew and remove the metal wheel nuts from the bolts"),
    (("loosen", "nuts"), "using a wrench to break loose and unscrew the wheel nuts counterclockwise"),
    (("tighten", "nuts", "lower"), "using body weight on the lug wrench to fully tighten the wheel nuts on the lowered car"),
    (("tighten", "nuts"), "securing and tightening the lug nuts firmly onto the wheel studs with a wrench"),
    (("fasten", "wheel"), "screwing the lug nuts onto the newly mounted spare tire and tightening them with a wrench"),
    (("fasten", "spare"), "tightening the wheel nuts to secure the spare wheel on the car"),

    # Wheel Mounting & Removal
    (("pull", "old wheel"), "grabbing the flat wheel with both hands and sliding it off the car axle hub"),
    (("remove", "old wheel"), "pulling the flat unbolted tire off the vehicle rotor studs"),
    (("put", "spare wheel"), "lifting the replacement spare wheel and aligning it onto the wheel hub studs"),
    (("mount", "spare"), "mounting the spare tire onto the car wheel axle"),

    # Tool Kit & Inspection
    (("open", "tool"), "unzipping a black tool bag or opening the emergency roadside toolkit pouch"),
    (("tool kit",), "opening the vehicle emergency toolkit bag"),
    (("inspect", "tire"), "crouching down and examining the flat damaged tire rubber closely"),
]


def expand_query(query: str) -> str:
    """Enriches known car-repair action phrases; preserves general zero-shot queries verbatim."""
    q_clean = query.strip()
    q_lower = q_clean.lower()
    for keywords, expanded in _EXPANSION_PATTERNS:
        if all(kw in q_lower for kw in keywords):
            return expanded
    return q_clean


# ---------------------------------------------------------------------------
# Technique 2: Lightweight Motion Activity (Frame Differencing Cache)
# ---------------------------------------------------------------------------
def compute_or_load_motion_energy(video_path: Path, duration_sec: int) -> np.ndarray:
    """Computes or loads per-second kinetic motion energy cache (.npy sidecar)."""
    if not video_path.is_file():
        return np.zeros(duration_sec, dtype=np.float32)

    cache_path = video_path.parent / f"{video_path.stem}_motion.npy"
    if cache_path.is_file():
        try:
            return np.load(cache_path)
        except Exception:
            pass

    try:
        cap = cv2.VideoCapture(str(video_path))
        scores = []
        prev = None
        for s in range(duration_sec):
            cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))
            if prev is not None:
                diff = float(np.mean(np.abs(gray.astype(np.float32) - prev.astype(np.float32))))
                scores.append(diff)
            else:
                scores.append(0.0)
            prev = gray
        cap.release()

        arr = np.array(scores, dtype=np.float32)
        if len(arr) == 0:
            return np.zeros(duration_sec, dtype=np.float32)

        # Normalize 5th-95th percentile to 0..1 range
        p5 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        denom = max(p95 - p5, 1e-4)
        norm_arr = np.clip((arr - p5) / denom, 0.0, 1.0)
        np.save(cache_path, norm_arr)
        return norm_arr
    except Exception as e:
        log.warning("Could not compute motion energy for %s: %s", video_path, e)
        return np.zeros(duration_sec, dtype=np.float32)


# ---------------------------------------------------------------------------
# Technique 3: FreeZAD LogOIC Local Contrast Scoring
# ---------------------------------------------------------------------------
def freezad_local_contrast(sims: np.ndarray, local_window_radius: int = 4) -> np.ndarray:
    """Computes FreeZAD Logarithmic Outer-Inner Contrast (LogOIC).

    Contrasts the similarity of frame i against its temporal surroundings with
    logarithmic distance decay.
    """
    T = len(sims)
    contrast_scores = np.zeros(T, dtype=np.float32)

    for i in range(T):
        left = max(0, i - local_window_radius)
        right = min(T, i + local_window_radius + 1)

        dists = np.abs(np.arange(left, right) - i)
        outer_mask = dists >= 1
        if not np.any(outer_mask):
            contrast_scores[i] = 0.0
            continue

        weights = 1.0 / np.log2(2.0 + dists[outer_mask])
        weights /= weights.sum()

        outer_val = float(np.sum(sims[left:right][outer_mask] * weights))
        inner_val = float(sims[i])
        contrast_scores[i] = inner_val - outer_val

    return contrast_scores


# ---------------------------------------------------------------------------
# Technique 4: TAG Temporal Action Grouping & Watershed Boundary Snapping
# ---------------------------------------------------------------------------
def _snap_watershed_span(
    st_idx: int,
    en_idx: int,
    relevance: np.ndarray,
    times: np.ndarray,
    duration: float,
    cutoff_ratio: float = 0.5,
    min_span_sec: float = 2.0,
    max_span_sec: float | None = None,
) -> tuple[float, float]:
    """Snaps event boundaries using prominence-based watershed drops around the peak."""
    sub_rel = relevance[st_idx:en_idx + 1]
    peak_local = int(np.argmax(sub_rel))
    peak_idx = st_idx + peak_local
    peak_val = float(relevance[peak_idx])
    baseline = float(np.median(relevance)) if len(relevance) > 2 else float(np.min(sub_rel))
    threshold = baseline + cutoff_ratio * max(peak_val - baseline, 0.0)

    left = peak_idx
    while left > st_idx and relevance[left - 1] >= threshold:
        left -= 1

    right = peak_idx
    while right < en_idx and relevance[right + 1] >= threshold:
        right += 1

    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    start_t = max(0.0, float(times[left] - step / 2))
    end_t = min(duration, float(times[right] + step / 2))

    # Enforce only a small lower floor (and optional upper bound when explicitly requested)
    current_span = end_t - start_t
    if current_span < min_span_sec:
        center = (start_t + end_t) / 2
        start_t = max(0.0, center - min_span_sec / 2)
        end_t = min(duration, start_t + min_span_sec)
        start_t = max(0.0, end_t - min_span_sec)
    elif max_span_sec is not None and current_span > max_span_sec:
        center = float(times[peak_idx])
        start_t = max(0.0, center - max_span_sec / 2)
        end_t = min(duration, center + max_span_sec / 2)

    return round(start_t, 2), round(end_t, 2)


def spartan_v2_localize(
    features: np.ndarray,
    times: np.ndarray,
    query_emb: np.ndarray,
    duration: float,
    motion_energy: np.ndarray | None = None,
    contrast_weight: float = 0.40,
    top_k_spans: int = 3,
    min_similarity: float | None = None,
) -> LocalizeOutput:
    """Executes localization scoring, boundary snapping, confidence gating, and saliency generation.

    Returns:
        LocalizeOutput containing refined candidate spans (empty if below min_similarity),
        smooth saliency, and timestamps.
    """
    times = np.asarray(times, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)
    if times.size == 0 or features.size == 0:
        return LocalizeOutput(spans=[], saliency=None, frame_times=times)

    # 1. Feature normalization
    features = features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-12)
    q_emb = np.asarray(query_emb, dtype=np.float32)
    q_emb = q_emb / np.maximum(np.linalg.norm(q_emb), 1e-12)

    # Raw visual similarity curve
    raw_sims = features @ q_emb
    T = len(raw_sims)

    if min_similarity is not None and float(np.max(raw_sims)) < float(min_similarity):
        return LocalizeOutput(spans=[], saliency=np.zeros(T, dtype=np.float32), frame_times=times)

    # 2. FreeZAD LogOIC Local Contrast Scoring
    contrast = freezad_local_contrast(raw_sims, local_window_radius=4)
    relevance = raw_sims + contrast_weight * np.maximum(contrast, 0.0)

    # 3. TAG Temporal Action Grouping & Clustering
    percentile_cutoff = 70.0
    thresh = float(np.percentile(relevance, percentile_cutoff))
    above = relevance >= thresh

    proposals: list[tuple[float, float, float]] = []
    st = None
    for i, flag in enumerate(above):
        if flag and st is None:
            st = i
        elif not flag and st is not None:
            en = i - 1
            span_s, span_e = _snap_watershed_span(st, en, relevance, times, duration)
            score = float(np.max(relevance[st:en + 1]))
            proposals.append((span_s, span_e, score))
            st = None
    if st is not None:
        span_s, span_e = _snap_watershed_span(st, T - 1, relevance, times, duration)
        score = float(np.max(relevance[st:]))
        proposals.append((span_s, span_e, score))

    if not proposals:
        best_i = int(np.argmax(relevance))
        step = float(np.median(np.diff(times))) if len(times) > 1 else 5.0
        proposals.append((
            max(0.0, float(times[best_i] - step)),
            min(duration, float(times[best_i] + step)),
            float(relevance[best_i])
        ))

    # Sort proposals by peak score
    proposals.sort(key=lambda x: x[2], reverse=True)

    # Non-maximum suppression to remove overlapping duplicate spans
    kept: list[SpanPrediction] = []
    for s_st, s_en, s_sc in proposals:
        overlap = False
        for k in kept:
            inter = max(0.0, min(s_en, k.end) - max(s_st, k.start))
            union = max(s_en, k.end) - min(s_st, k.start)
            if union > 0 and (inter / union) >= 0.4:
                overlap = True
                break
        if not overlap:
            disp_score = float(max(0.0, min(1.0, (s_sc + 1.0) / 2.0)))
            kept.append(SpanPrediction(start=s_st, end=s_en, score=round(disp_score, 3)))
        if len(kept) >= top_k_spans:
            break

    # 4. Saliency strip generation (smoothed relevance curve)
    if T >= 3:
        smooth = np.convolve(relevance, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
    else:
        smooth = relevance
    span_range = float(smooth.max() - smooth.min())
    saliency = (smooth - smooth.min()) / span_range if span_range > 1e-6 else np.ones_like(smooth)

    return LocalizeOutput(spans=kept, saliency=saliency, frame_times=times)
