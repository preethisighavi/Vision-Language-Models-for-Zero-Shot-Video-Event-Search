"""Automatic video event and action prompt discovery for zero-shot search."""

import logging
from typing import Sequence
import numpy as np
from sqlmodel import select

from app.db.session import session_scope
from app.db.tables import Video, Window
from app.index.factory import get_index
from app.models.registry import get_registry

log = logging.getLogger(__name__)

# Comprehensive multi-domain action bank for zero-shot prompt discovery
ACTION_CANDIDATES: list[str] = [
    # Automotive, mechanical & roadside maintenance
    "a man fastens the spare wheel",
    "a man replaces the tire on a car",
    "loosening the lug nuts on a wheel with a wrench",
    "jacking up a car on the side of the road",
    "tightening bolts with a lug wrench",
    "placing the flat tire into the trunk",
    "inspecting a damaged tire on a vehicle",
    "working underneath the car chassis",
    "checking the engine under the hood",
    "washing and drying a car with a cloth",

    # Cooking & kitchen
    "a man is cooking pasta in a kitchen",
    "a chef slices vegetables on a cutting board",
    "a woman is slicing an onion",
    "a person stirring food in a hot pan",
    "pouring ingredients into a mixing bowl",
    "baking bread in an oven",
    "boiling water in a pot on the stove",
    "spreading butter or sauce on bread",

    # Sports, fitness & outdoor recreation
    "people playing basketball in a gym",
    "a basketball player shoots and scores",
    "a soccer player kicks the ball into the goal",
    "a tennis player serves the ball across the court",
    "a man is lifting heavy weights in a gym",
    "running and jogging along a track or road",
    "two fighters boxing in a ring",
    "swimming laps in a swimming pool",
    "riding a bicycle on a road or trail",
    "skateboarding and performing tricks",

    # Music, dance & performance
    "a man plays the guitar on a sofa",
    "a boy is playing the piano",
    "a woman is singing into a microphone on stage",
    "a cartoon character is dancing on stage",
    "playing the drums with drumsticks",
    "people dancing together at a celebration",

    # Animals & nature
    "a dog catches a frisbee in the park",
    "a dog is running along the beach",
    "a cat plays with a ball of yarn",
    "a playful puppy running across the grass",
    "birds flying across the sky",
    "a squirrel eating nuts on a branch",

    # Daily life, crafts & household
    "a car drives on a highway at sunset",
    "a woman applies makeup in front of a mirror",
    "folding paper and making origami crafts",
    "drawing and sketching on a notepad",
    "a baby is laughing and smiling",
    "typing on a laptop keyboard at a desk",
    "drinking coffee or tea from a mug",
    "walking down a busy city street",
    "cleaning and wiping down a table",
]


def discover_video_prompts(video_id: str, model_id: str | None = None, top_k: int = 5) -> list[str]:
    """Scores candidate action prompts against the video's window embeddings to find the most relevant actions."""
    registry = get_registry()
    chosen_model = model_id or registry.default_id
    if not chosen_model:
        return []

    try:
        adapter = registry.get(chosen_model)
    except Exception as exc:
        log.warning("Could not load adapter %s for prompt discovery: %s", chosen_model, exc)
        return []

    with session_scope() as s:
        video = s.get(Video, video_id)
        if not video:
            return []
        collection = video.collection
        windows = s.exec(select(Window).where(Window.video_id == video_id).order_by(Window.start)).all()

    if not windows:
        return []

    window_ids = [w.id for w in windows]
    try:
        idx = get_index(chosen_model, collection)
        window_vectors = idx.get(window_ids)
    except Exception as exc:
        log.warning("Could not read index vectors for %s: %s", video_id, exc)
        return []

    if window_vectors is None or len(window_vectors) == 0:
        return []

    # Contrastive mean subtraction to elevate dynamic action signals over static background
    v_mean = np.mean(window_vectors, axis=0, keepdims=True)
    v_diff = window_vectors - 0.70 * v_mean
    v_norms = np.linalg.norm(v_diff, axis=-1, keepdims=True)
    v_norms[v_norms == 0] = 1.0
    v_contrast = v_diff / v_norms

    # Encode candidate prompts
    text_encs = adapter.encode_text(ACTION_CANDIDATES)
    text_mat = np.stack([np.squeeze(t.embedding) for t in text_encs])  # (N_candidates, D)
    text_norms = np.linalg.norm(text_mat, axis=-1, keepdims=True)
    text_norms[text_norms == 0] = 1.0
    text_mat = text_mat / text_norms

    # Similarity matrix: (N_candidates, N_windows)
    sims = np.dot(text_mat, v_contrast.T)
    # Best window match score for each candidate
    candidate_scores = np.max(sims, axis=1)

    # Sort descending
    top_indices = np.argsort(-candidate_scores)[:top_k]
    return [ACTION_CANDIDATES[i] for i in top_indices]


def ensure_video_prompts(video_id: str, model_id: str | None = None, top_k: int = 5) -> list[str]:
    """Returns video captions if present, otherwise discovers top prompts using VLM and saves them."""
    with session_scope() as s:
        video = s.get(Video, video_id)
        if not video:
            return []
        if video.captions:
            existing = [c.strip() for c in video.captions.split("|") if c.strip()]
            if existing:
                return existing

    prompts = discover_video_prompts(video_id, model_id=model_id, top_k=top_k)
    if prompts:
        with session_scope() as s:
            video = s.get(Video, video_id)
            if video and not video.captions:
                video.captions = "|".join(prompts)
                s.add(video)
                s.commit()
    return prompts
