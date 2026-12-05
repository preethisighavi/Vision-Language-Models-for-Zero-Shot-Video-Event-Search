"""Independent adapters for the five local video retrieval models."""

import importlib.util
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from app.models.base import (
    Candidate, LocalizeOutput, ModelAdapter, SpanPrediction, TextEncoding, WindowContext,
    WindowEncoding, l2_normalize,
)
from app.services.spartan_v2 import min_cosine_for_model, spartan_v2_localize


REPO_ROOT = Path(__file__).resolve().parents[4]
DATA298B = REPO_ROOT.parent


def _resolve_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _from_pretrained(loader, source: str, **kwargs):
    """Load local cached HuggingFace assets immediately; fall back to network unless OFFLINE_ONLY=1."""
    try:
        return loader.from_pretrained(source, local_files_only=True, **kwargs)
    except OSError:
        if os.getenv("OFFLINE_ONLY") == "1":
            raise
        return loader.from_pretrained(source, **kwargs)


def _source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _display_score(cosine: float) -> float:
    """Map a cosine similarity into the API's 0–1 display range."""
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


def _tfvtg_iou_1d(candidates: np.ndarray, gt: np.ndarray) -> np.ndarray:
    start, end = candidates[:, 0], candidates[:, 1]
    s, e = gt[0], gt[1]
    inter = np.maximum(0, np.minimum(end, e) - np.maximum(start, s))
    union = np.maximum(end, e) - np.minimum(start, s)
    return inter / np.maximum(union, 1e-12)


def _tfvtg_select_proposal(inputs: np.ndarray, gamma: float = 0.6) -> np.ndarray:
    """Consensus ranking via IoU density weighting (from TF-VTG llm_prompting.py)"""
    if len(inputs) == 0:
        return np.array([])
    weights = np.clip(inputs[:, -1], a_min=0, a_max=None)
    proposals = inputs[:, :-1]
    scores = np.zeros_like(weights)
    for j in range(scores.shape[0]):
        iou = _tfvtg_iou_1d(proposals, proposals[j])
        scores[j] += ((iou ** gamma) * weights).sum()
    idx = np.argsort(-scores)
    return inputs[idx]


def _get_dynamic_scores_tfvtg(scores: np.ndarray, sigma: float = 1.0, ths: float = 0.0005) -> tuple[np.ndarray, np.ndarray]:
    """TF-VTG Dynamic score detection via Gaussian smoothing & gradient inflection"""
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


class _RetrievalOnly:
    supports_rerank = False
    supports_localize = True
    window_seconds = 10.0
    window_stride = 5.0
    subclip_seconds: float | None = None

    def rerank(self, text: TextEncoding, candidates: Sequence[Candidate]) -> list[float]:
        return [candidate.stage1_score for candidate in candidates]

    def localize(self, text: TextEncoding, frame_features: np.ndarray,
                 frame_times: np.ndarray) -> LocalizeOutput:
        times = np.asarray(frame_times, dtype=np.float32)
        features = np.asarray(frame_features, dtype=np.float32)
        if times.size == 0 or features.size == 0:
            return LocalizeOutput(spans=[], saliency=None, frame_times=times)

        step_sec = float(np.median(np.diff(times))) if len(times) > 1 else 5.0
        duration = float(times.max() + step_sec) if len(times) > 0 else 300.0

        return spartan_v2_localize(
            features=features,
            times=times,
            query_emb=text.embedding,
            duration=duration,
            contrast_weight=0.40,
            top_k_spans=3,
            min_similarity=min_cosine_for_model(getattr(self, "id", "")),
        )

    def encode_windows(
        self,
        batch_frames: Sequence[np.ndarray],
        batch_times: Sequence[np.ndarray],
        batch_contexts: Sequence[WindowContext | None] | None = None,
    ) -> list[WindowEncoding]:
        contexts = batch_contexts or [None] * len(batch_frames)
        return [
            self.encode_window(frames, times, ctx)
            for frames, times, ctx in zip(batch_frames, batch_times, contexts)
        ]

    def fuse(self, stage1: float, rerank: float | None) -> float:
        return _display_score(stage1)


class SpartanVLMAdapter(_RetrievalOnly):
    embedding_dim = 256
    frames_per_window = 4
    subclip_seconds = 2.0

    def __init__(self, model_id: str, checkpoint: str = "", model_dir: str = "", device: str = "auto"):
        self.id = model_id
        in_repo = REPO_ROOT / "models" / "SpartanVLM"
        root_model_dir = REPO_ROOT / "SpartanVLM"
        default_dir = in_repo if in_repo.exists() else root_model_dir if root_model_dir.exists() else DATA298B / "SpartanVLM"
        self.model_dir = Path(model_dir or os.getenv("SPARTAN_MODEL_DIR") or default_dir)
        default_checkpoint = self.model_dir / "Spartan_VRLM.pth.tar"
        if not default_checkpoint.is_file():
            local_checkpoint = DATA298B / "SpartanVLM" / "Spartan_VRLM.pth.tar"
            if local_checkpoint.is_file():
                default_checkpoint = local_checkpoint
        self.checkpoint = Path(checkpoint or os.getenv("SPARTAN_CHECKPOINT") or default_checkpoint)
        self.device = _resolve_device(device)
        self.model = None
        self.preprocessor = None

    def load(self) -> None:
        import torch

        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Spartan VLM weights are missing: {self.checkpoint}")
        model_source = _source_module("spartan_local_model", self.model_dir / "model.py")
        prep_source = _source_module("spartan_local_preprocessor", self.model_dir / "data_pipeline.py")
        self.preprocessor = prep_source.SpartanPreprocessor(max_seq_length=32)
        self.model = model_source.load_spartan_vlm(self.checkpoint, self.device)
        self.model.eval()

    def encode_text(self, texts: Sequence[str]) -> list[TextEncoding]:
        import torch

        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Spartan VLM is not loaded")
        input_ids, attention_mask = self.preprocessor.process_text(list(texts))
        with torch.inference_mode():
            vectors = self.model.encode_text(input_ids.to(self.device), attention_mask.to(self.device)).cpu().numpy()
        return [TextEncoding(embedding=v) for v in l2_normalize(vectors)]

    def encode_window(self, frames: np.ndarray, times: np.ndarray,
                      context: WindowContext | None = None) -> WindowEncoding:
        return self.encode_windows([frames], [times], [context])[0]

    def encode_windows(self, batch_frames: Sequence[np.ndarray], batch_times: Sequence[np.ndarray],
                       batch_contexts: Sequence[WindowContext | None] | None = None) -> list[WindowEncoding]:
        import torch
        from PIL import Image

        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Spartan VLM is not loaded")
        if not batch_frames:
            return []
        clips = torch.stack([
            torch.stack([self.preprocessor.vision_transform(Image.fromarray(frame)) for frame in frames])
            for frames in batch_frames
        ])
        with torch.inference_mode():
            vectors = self.model.encode_video(clips.to(self.device)).cpu().numpy()
        normed = l2_normalize(vectors)
        return [
            WindowEncoding(
                embedding=normed[i],
                frame_features=normed[i][None, :].astype(np.float16),
                frame_times=np.array([float(np.mean(times))], dtype=np.float32),
            )
            for i, times in enumerate(batch_times)
        ]


class InternVLAdapter(_RetrievalOnly):
    """InternVL UI option backed by the user's local InternVideo2-CLIP ONNX export."""

    embedding_dim = 512
    frames_per_window = 8
    subclip_seconds = float(os.getenv("INTERNVL_SUBCLIP_SECONDS") or 4.0)

    def __init__(self, model_id: str, vision_model: str = "", text_model: str = "", tokenizer_dir: str = ""):
        self.id = model_id
        in_repo = REPO_ROOT / "models" / "InternVL"
        root_model_dir = REPO_ROOT / "InternVL"
        default_iv = in_repo if in_repo.exists() else root_model_dir if root_model_dir.exists() else DATA298B / "InternVL"
        source_dir = (DATA298B / "InternVideo2_CLIP") if (DATA298B / "InternVideo2_CLIP").exists() else default_iv
        self.vision_model = Path(vision_model or os.getenv("INTERNVL_VISION_ONNX") or source_dir / "iv2clip_vision_fp16.onnx")
        self.text_model = Path(text_model or os.getenv("INTERNVL_TEXT_ONNX") or source_dir / "iv2clip_text_fp16.onnx")
        self.tokenizer_dir = Path(tokenizer_dir or os.getenv("INTERNVL_TOKENIZER_DIR") or source_dir / "tokenizer")
        self.vision_session = None
        self.text_session = None
        self.tokenizer = None

    def load(self) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        for path in (self.vision_model, self.text_model):
            if not path.is_file():
                raise FileNotFoundError(f"InternVL ONNX weights are missing: {path}")
        if not self.tokenizer_dir.is_dir():
            raise FileNotFoundError(f"InternVL tokenizer is missing: {self.tokenizer_dir}")
        options = ort.SessionOptions()
        threads = min(8, os.cpu_count() or 4)
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.text_session = ort.InferenceSession(str(self.text_model), providers=["CPUExecutionProvider"], sess_options=options)
        self.vision_session = ort.InferenceSession(str(self.vision_model), providers=["CPUExecutionProvider"], sess_options=options)
        self.tokenizer = _from_pretrained(AutoTokenizer, str(self.tokenizer_dir))

    def encode_text(self, texts: Sequence[str]) -> list[TextEncoding]:
        if self.text_session is None or self.tokenizer is None:
            raise RuntimeError("InternVL is not loaded")
        tokens = self.tokenizer(list(texts), padding="max_length", max_length=77,
                                truncation=True, return_tensors="np")
        vectors = self.text_session.run(None, {
            "input_ids": tokens["input_ids"].astype(np.int64),
            "attention_mask": tokens["attention_mask"].astype(np.int64),
        })[0]
        return [TextEncoding(embedding=v) for v in l2_normalize(np.asarray(vectors, dtype=np.float32))]

    def encode_window(self, frames: np.ndarray, times: np.ndarray,
                      context: WindowContext | None = None) -> WindowEncoding:
        return self.encode_windows([frames], [times], [context])[0]

    def encode_windows(self, batch_frames: Sequence[np.ndarray], batch_times: Sequence[np.ndarray],
                       batch_contexts: Sequence[WindowContext | None] | None = None) -> list[WindowEncoding]:
        from PIL import Image
        from torchvision import transforms

        if self.vision_session is None:
            raise RuntimeError("InternVL is not loaded")
        if not batch_frames:
            return []
        transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        batch_pixels = np.stack([
            np.stack([transform(Image.fromarray(frame)).numpy() for frame in frames], axis=0)
            for frames in batch_frames
        ], axis=0).astype(np.float32)
        vectors = self.vision_session.run(None, {"image": batch_pixels})[0]
        normed = l2_normalize(np.asarray(vectors, dtype=np.float32).reshape(len(batch_frames), -1))
        return [
            WindowEncoding(
                embedding=normed[i],
                frame_features=normed[i][None, :].astype(np.float16),
                frame_times=np.array([float(np.mean(times))], dtype=np.float32),
            )
            for i, times in enumerate(batch_times)
        ]


class CLIPAdapter(_RetrievalOnly):
    embedding_dim = 512
    frames_per_window = 8

    def __init__(self, model_id, device="auto", checkpoint=""):
        self.id, self.device = model_id, _resolve_device(device)
        self.checkpoint = str(checkpoint or DATA298B / "clipweight/best.pt")
        self.model = None

    def load(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        name = "openai/clip-vit-base-patch32"
        self.processor = _from_pretrained(CLIPProcessor, name)
        self.model = _from_pretrained(CLIPModel, name)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        self.model.load_state_dict({k.removeprefix("clip."): v for k, v in state.items()}, strict=True)
        self.model.to(self.device).eval()

    def encode_text(self, texts):
        import torch
        inputs = self.processor(text=list(texts), padding=True, truncation=True, max_length=32, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            vectors = self.model.get_text_features(**inputs)
            if not isinstance(vectors, torch.Tensor): vectors = vectors.pooler_output
        return [TextEncoding(embedding=v) for v in l2_normalize(vectors.cpu().numpy())]

    def encode_window(self, frames, times, context=None):
        return self.encode_windows([frames], [times], [context])[0]

    def encode_windows(self, batch_frames, batch_times, batch_contexts=None):
        import torch
        if not batch_frames:
            return []
        flat_images = [frame for frames in batch_frames for frame in frames]
        inputs = self.processor(images=flat_images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            vectors = self.model.get_image_features(**inputs)
            if not isinstance(vectors, torch.Tensor): vectors = vectors.pooler_output
        normed = l2_normalize(vectors.cpu().numpy())
        out, offset = [], 0
        for frames, times in zip(batch_frames, batch_times):
            count = len(frames)
            chunk = normed[offset:offset + count]
            offset += count
            out.append(WindowEncoding(
                embedding=l2_normalize(chunk.mean(0)),
                frame_features=chunk.astype(np.float16),
                frame_times=np.asarray(times, dtype=np.float32),
            ))
        return out


class BLIPAdapter(CLIPAdapter):
    embedding_dim = 256

    def __init__(self, model_id, device="auto", checkpoint=""):
        super().__init__(model_id, device, checkpoint or str(DATA298B / "best_checkpoint"))

    def load(self):
        from transformers import BlipForImageTextRetrieval, BlipProcessor
        self.processor = _from_pretrained(BlipProcessor, self.checkpoint)
        self.model = _from_pretrained(BlipForImageTextRetrieval, self.checkpoint).to(self.device).eval()

    def encode_text(self, texts):
        import torch
        inputs = self.processor(text=list(texts), padding=True, truncation=True, max_length=32, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = self.model.text_encoder(**inputs, return_dict=True).last_hidden_state[:, 0]
            vectors = self.model.text_proj(hidden).cpu().numpy()
        return [TextEncoding(embedding=v) for v in l2_normalize(vectors)]

    def encode_windows(self, batch_frames, batch_times, batch_contexts=None):
        import torch
        if not batch_frames:
            return []
        flat_images = [frame for frames in batch_frames for frame in frames]
        inputs = self.processor(images=flat_images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = self.model.vision_model(**inputs, return_dict=True).last_hidden_state[:, 0]
            normed = l2_normalize(self.model.vision_proj(hidden).cpu().numpy())
        out, offset = [], 0
        for frames, times in zip(batch_frames, batch_times):
            count = len(frames)
            chunk = normed[offset:offset + count]
            offset += count
            out.append(WindowEncoding(
                embedding=l2_normalize(chunk.mean(0)),
                frame_features=chunk.astype(np.float16),
                frame_times=np.asarray(times, dtype=np.float32),
            ))
        return out


class FlamingoAdapter(CLIPAdapter):
    def __init__(self, model_id, device="auto", checkpoint=""):
        super().__init__(model_id, device, checkpoint or str(DATA298B / "flamingo/best_model.pt"))

    def load(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, CLIPModel, CLIPProcessor
        source_path = REPO_ROOT / "models" / "Flamingo" / "model.py"
        if not source_path.is_file():
            source_path = REPO_ROOT / "Flamingo" / "model.py"
        source = _source_module("flamingo_local", source_path)
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        cfg = ckpt["model_config"]
        self.tokenizer = _from_pretrained(AutoTokenizer, cfg["llm_name"])
        self.tokenizer.pad_token = self.tokenizer.eos_token
        llm = _from_pretrained(AutoModelForCausalLM, cfg["llm_name"])
        self.model = source.FlamingoVideoModel(llm, llm.config.hidden_size, llm.config.num_hidden_layers, **{k:v for k,v in cfg.items() if k != "llm_name"})
        missing, unexpected = self.model.load_state_dict(ckpt["model_state"], strict=False)
        if unexpected or any(not k.startswith("llm.") for k in missing):
            raise ValueError(f"Flamingo checkpoint mismatch: {missing}, {unexpected}")
        self.model.to(self.device).eval()
        name = "openai/clip-vit-large-patch14"
        self.vision = _from_pretrained(CLIPModel, name).to(self.device).eval()
        self.processor = _from_pretrained(CLIPProcessor, name)

    def encode_text(self, texts):
        import torch
        inputs = self.tokenizer(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            vectors = self.model.encode_text(**inputs).cpu().numpy()
        return [TextEncoding(embedding=v) for v in l2_normalize(vectors)]

    def encode_windows(self, batch_frames, batch_times, batch_contexts=None):
        import torch
        if not batch_frames:
            return []
        flat_images = [frame for frames in batch_frames for frame in frames]
        inputs = self.processor(images=flat_images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            flat_feat = self.vision.get_image_features(**inputs)
            if not isinstance(flat_feat, torch.Tensor): flat_feat = flat_feat.pooler_output
            flat_feat = torch.nn.functional.normalize(flat_feat, dim=-1)
            per_frame_all = torch.nn.functional.normalize(self.model.video_proj(flat_feat), dim=-1).cpu().numpy()
        # Encode pooled video embeddings (supports uniform T per window in batches)
        out, offset = [], 0
        lengths = [len(frames) for frames in batch_frames]
        uniform = len(set(lengths)) == 1
        if uniform:
            stacked = flat_feat.view(len(batch_frames), lengths[0], -1)
            with torch.inference_mode():
                vecs = l2_normalize(self.model.encode_video(stacked).cpu().numpy())
            for i, (frames, times) in enumerate(zip(batch_frames, batch_times)):
                count = len(frames)
                pf = per_frame_all[offset:offset + count]
                offset += count
                out.append(WindowEncoding(
                    embedding=vecs[i],
                    frame_features=pf.astype(np.float16),
                    frame_times=np.asarray(times, dtype=np.float32),
                ))
        else:
            for frames, times in zip(batch_frames, batch_times):
                count = len(frames)
                sub = flat_feat[offset:offset + count]
                pf = per_frame_all[offset:offset + count]
                offset += count
                with torch.inference_mode():
                    vec = self.model.encode_video(sub[None]).cpu().numpy()[0]
                out.append(WindowEncoding(
                    embedding=l2_normalize(vec),
                    frame_features=pf.astype(np.float16),
                    frame_times=np.asarray(times, dtype=np.float32),
                ))
        return out
