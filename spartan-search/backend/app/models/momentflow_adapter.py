"""MomentFlow Model Adapter for Spartan Search platform."""
from __future__ import annotations

import logging
from typing import Sequence
import numpy as np

from app.models.base import (
    Candidate, LocalizeOutput, ModelAdapter, SpanPrediction, TextEncoding,
    WindowContext, WindowEncoding, l2_normalize,
)
from app.services.momentflow_engine import get_fast_vlm, get_mobile_clip

logger = logging.getLogger("spartan.adapter.momentflow")


def _display_score(cosine: float) -> float:
    return max(0.0, min(1.0, (float(cosine) + 1.0) / 2.0))


def _spans_from_saliency(saliency: np.ndarray, times: np.ndarray, threshold: float = 0.5) -> list[SpanPrediction]:
    above = saliency >= threshold
    spans: list[SpanPrediction] = []
    start = None
    for i, flag in enumerate(above):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append(_span(saliency, times, start, i - 1))
            start = None
    if start is not None:
        spans.append(_span(saliency, times, start, len(saliency) - 1))
    spans.sort(key=lambda s: s.score, reverse=True)
    return spans


def _span(saliency: np.ndarray, times: np.ndarray, first: int, last: int) -> SpanPrediction:
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    return SpanPrediction(
        start=max(0.0, float(times[first]) - step / 2),
        end=float(times[last]) + step / 2,
        score=float(saliency[first:last + 1].mean()),
    )


class MomentFlowAdapter:
    """Apple MobileCLIP-B + FastVLM-0.5B two-stage video moment retrieval adapter."""

    id: str = "momentflow"
    embedding_dim: int = 512
    frames_per_window: int = 16
    window_seconds: float = 8.0
    window_stride: float = 4.0
    supports_rerank: bool = True
    supports_localize: bool = True

    def __init__(self, model_id: str = "momentflow", **kwargs):
        self.id = model_id

    def load(self) -> None:
        get_mobile_clip()
        get_fast_vlm()

    def encode_text(self, texts: Sequence[str]) -> list[TextEncoding]:
        encoder = get_mobile_clip()
        encodings = []
        for text in texts:
            vec = encoder.text(text)
            encodings.append(TextEncoding(embedding=vec, token_states=None))
        return encodings

    def encode_window(
        self, frames: np.ndarray, times: np.ndarray, context: WindowContext | None = None
    ) -> WindowEncoding:
        """frames: (T, H, W, 3) uint8 RGB."""
        from PIL import Image
        encoder = get_mobile_clip()
        pil_images = [Image.fromarray(f) for f in frames]
        frame_feats = encoder.images(pil_images)  # (T, 512)
        window_vec = l2_normalize(frame_feats.mean(axis=0, keepdims=True))[0]
        return WindowEncoding(
            embedding=window_vec,
            frame_features=frame_feats.astype(np.float16),
            frame_times=times.astype(np.float32),
        )

    def rerank(self, text: TextEncoding, candidates: Sequence[Candidate]) -> list[float]:
        q = np.asarray(text.embedding, dtype=np.float32)
        scores = []
        for c in candidates:
            if c.frame_features is not None and len(c.frame_features) > 0:
                ff = np.asarray(c.frame_features, dtype=np.float32)
                sims = ff @ q
                scores.append(float(sims.max()))
            else:
                scores.append(float(c.stage1_score))
        return scores

    def localize(
        self, text: TextEncoding, frame_features: np.ndarray, frame_times: np.ndarray
    ) -> LocalizeOutput:
        if len(frame_features) == 0 or len(frame_times) == 0:
            return LocalizeOutput(spans=[], saliency=None, frame_times=frame_times)
        q = np.asarray(text.embedding, dtype=np.float32)
        ff = np.asarray(frame_features, dtype=np.float32)
        sims = ff @ q
        saliency = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
        spans = _spans_from_saliency(saliency, frame_times, threshold=0.5)
        if not spans:
            peak_idx = int(np.argmax(sims))
            peak_t = float(frame_times[peak_idx])
            spans = [SpanPrediction(
                start=max(0.0, peak_t - 2.0),
                end=peak_t + 2.0,
                score=float(saliency[peak_idx]),
            )]
        return LocalizeOutput(spans=spans, saliency=saliency, frame_times=frame_times)

    def fuse(self, stage1: float, rerank: float | None) -> float:
        s1 = _display_score(stage1)
        if rerank is None:
            return s1
        r = _display_score(rerank)
        return round(0.4 * s1 + 0.6 * r, 4)
