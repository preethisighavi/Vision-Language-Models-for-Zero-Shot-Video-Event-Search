import numpy as np

from app.index.numpy_index import NumpyIndex
from app.models.base import SpanPrediction
from app.models.mock import MockAdapter
from app.services.localize_service import clean_spans, saliency_strip
from app.services.media import compute_windows, segment_times


def test_clean_spans_nms_merge_min_length_and_cap():
    spans = [
        SpanPrediction(2.0, 6.0, 0.9),
        SpanPrediction(2.5, 6.5, 0.8),  # IoU > 0.5 with the first: suppressed
        SpanPrediction(5.5, 8.0, 0.7),  # overlaps the first: merged into it
        SpanPrediction(10.0, 10.2, 0.6),  # too short: widened to 1 s
        SpanPrediction(12.0, 13.0, 0.5),
        SpanPrediction(14.0, 15.0, 0.4),  # 4th span: dropped by the cap
    ]
    out = clean_spans(spans, duration=20.0)
    assert len(out) == 3
    assert (out[0].start, out[0].end, out[0].score) == (2.0, 8.0, 0.9)
    assert abs((out[1].end - out[1].start) - 1.0) < 1e-6
    assert all(a.score >= b.score for a, b in zip(out, out[1:]))


def test_clean_spans_clips_to_duration():
    out = clean_spans([SpanPrediction(-3.0, 50.0, 0.5)], duration=12.0)
    assert (out[0].start, out[0].end) == (0.0, 12.0)


def test_windows_and_segment_sampling():
    assert compute_windows(8.0, 10.0, 5.0, whole_clip=False) == [(0.0, 8.0)]
    assert compute_windows(45.0, 10.0, 5.0, whole_clip=True) == [(0.0, 45.0)]
    windows = compute_windows(27.0, 10.0, 5.0, whole_clip=False)
    assert windows[0] == (0.0, 10.0) and windows[-1][1] == 27.0
    assert all(b - a <= 10.0 for a, b in windows)
    np.testing.assert_allclose(segment_times(0, 10, 5), [1, 3, 5, 7, 9])


def test_saliency_strip_is_per_second():
    strip = saliency_strip(np.array([0.2, 0.9, 0.2], np.float32), np.array([1.0, 3.0, 5.0], np.float32), duration=6.0)
    assert len(strip) == 6 and max(strip) <= 1.0 and strip[2] > strip[0]


def test_numpy_index_roundtrip(tmp_path):
    index = NumpyIndex(tmp_path / "idx")
    vecs = np.eye(3, dtype=np.float32)
    index.upsert(["a", "b", "c"], vecs, [{"video_id": "v1"}, {"video_id": "v2"}, {"video_id": "v2"}])
    assert index.count() == 3
    assert index.has_ids(["a", "b"]) and not index.has_ids(["a", "missing"])
    assert index.search(np.array([0, 1, 0], np.float32), k=1)[0][0] == "b"
    filtered = index.search(np.array([1, 0, 0], np.float32), k=3, filter={"video_id": "v2"})
    assert {h[0] for h in filtered} == {"b", "c"}
    index.upsert(["a"], np.array([[0, 0, 1]], np.float32), [{"video_id": "v1"}])
    assert index.count() == 3 and index.search(np.array([0, 0, 1], np.float32), k=1)[0][0] in {"a", "c"}
    index.delete(["a", "b"])
    assert NumpyIndex(tmp_path / "idx").count() == 1  # persisted


def test_mock_is_deterministic_and_word_aware():
    m = MockAdapter(latency=False)
    a = m.encode_text(["a man is cooking pasta"])[0].embedding
    b = m.encode_text(["a man is cooking pasta"])[0].embedding
    near = m.encode_text(["man cooking"])[0].embedding
    far = m.encode_text(["a cat sleeps on a sofa"])[0].embedding
    np.testing.assert_array_equal(a, b)
    assert float(a @ near) > float(a @ far) + 0.3
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
    assert 0.0 <= m.fuse(0.9, None) <= 1.0


def test_zero_shot_query_preserved_and_natural_span_lengths():
    from app.services.spartan_v2 import expand_query, spartan_v2_localize

    assert expand_query("a car going in a forest") == "a car going in a forest"

    # Brief 3s event inside a 300s timeline should stay brief (~3s), not forced to 10s
    times = np.arange(0.5, 300.0, 1.0, dtype=np.float32)
    feats = np.zeros((len(times), 4), dtype=np.float32)
    feats[:, 1] = 1.0
    feats[120:123] = [1.0, 0.0, 0.0, 0.0]
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    short_out = spartan_v2_localize(feats, times, q_emb, duration=300.0)
    assert short_out.spans
    s0 = short_out.spans[0]
    assert 118.0 <= s0.start <= 121.0 and 122.0 <= s0.end <= 125.0
    assert 2.0 <= (s0.end - s0.start) <= 6.0

    # Long 55s event should stay > 40s, not chopped off at 40s
    feats_long = np.zeros((len(times), 4), dtype=np.float32)
    feats_long[:, 1] = 1.0
    feats_long[60:115] = [1.0, 0.0, 0.0, 0.0]
    long_out = spartan_v2_localize(feats_long, times, q_emb, duration=300.0)
    assert long_out.spans
    assert (long_out.spans[0].end - long_out.spans[0].start) > 45.0


def test_single_video_rank_handles_multiframe_features(tmp_path, monkeypatch):
    import os
    from sqlmodel import SQLModel, Session, create_engine
    from app.config import get_settings
    from app.db.tables import Video, Window
    from app.index.numpy_index import NumpyIndex
    from app.models.base import TextEncoding
    from app.models.mock import MockAdapter
    from app.services import search_service
    from app.store.feature_store import FeatureStore

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    SQLModel.metadata.create_all(engine)
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    bg_emb = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    idx = NumpyIndex(tmp_path / "data" / "index" / "clip" / "uploads", dim=4)
    fs = FeatureStore(tmp_path / "data" / "features")

    with Session(engine) as session:
        session.add(Video(id="vid1", collection="uploads", title="forest", duration=30.0, status="ready"))
        for i, (st, en) in enumerate([(0.0, 10.0), (5.0, 15.0), (10.0, 20.0), (15.0, 25.0)]):
            wid = f"vid1_w{i:03d}"
            session.add(Window(id=wid, video_id="vid1", start=st, end=en))
            frames = np.tile(q_emb if i == 2 else bg_emb, (8, 1)).astype(np.float16)
            times = np.linspace(st + 0.5, en - 0.5, 8, dtype=np.float32)
            idx.upsert([wid], (q_emb if i == 2 else bg_emb)[None, :], [{"video_id": "vid1", "start": st, "end": en}])
            fs.put("clip", wid, frames, times)
        session.commit()

        adapter = MockAdapter(embedding_dim=4, latency=False)
        results, _ = search_service.rank(
            session, adapter, "clip", "uploads", TextEncoding(embedding=q_emb),
            top_k=1, rerank=False, video_id="vid1", timer=search_service._Timer(),
        )
        assert len(results) == 1 and results[0].spans[0].start == 10.0

    get_settings.cache_clear()


def test_not_found_rejection_and_clip_extraction_and_settings(tmp_path, monkeypatch):
    from app.config import get_settings
    from app.services import media
    from app.services.spartan_v2 import min_cosine_for_model, spartan_v2_localize

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.max_upload_mb == 1024
    assert settings.enable_prompt_discovery is False

    times = np.arange(0.5, 30.0, 1.0, dtype=np.float32)
    bg = np.zeros((len(times), 4), dtype=np.float32)
    bg[:, 1] = 1.0
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    out = spartan_v2_localize(bg, times, q_emb, duration=30.0, min_similarity=min_cosine_for_model("clip"))
    assert out.spans == []
    assert out.saliency is not None and len(out.saliency) == len(times)

    if media.ffmpeg_available():
        src = tmp_path / "sample.mp4"
        clip = tmp_path / "clip.mp4"
        media.make_test_video(src, "test", duration=6.0, color="0x0a66e0")
        frames, t_grid = media.extract_timeline_frames(src, fps=2.0)
        assert len(frames) >= 10 and frames.shape[1:] == (224, 224, 3) and len(t_grid) == len(frames)
        media.extract_clip(src, start=1.5, end=4.0, dest=clip)
        cinfo = media.probe(clip)
        assert cinfo.has_video and 1.8 <= cinfo.duration <= 3.2

    get_settings.cache_clear()


def test_subclip_temporal_density_for_video_models(tmp_path, monkeypatch):
    from sqlmodel import SQLModel, Session, create_engine, select
    from app.config import get_settings
    from app.db.tables import Video, Window
    from app.index.factory import reset_index_cache
    from app.models.base import WindowEncoding, l2_normalize
    from app.models.local_models import CLIPAdapter, InternVLAdapter, SpartanVLMAdapter, _RetrievalOnly
    from app.models.registry import reset_registry
    from app.services import ingest_service, localize_service, media
    from app.store.media_store import MediaStore

    assert SpartanVLMAdapter.subclip_seconds == 2.0
    assert InternVLAdapter.subclip_seconds >= 2.0
    assert CLIPAdapter.subclip_seconds is None

    if not media.ffmpeg_available():
        return

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    reset_registry()
    reset_index_cache()

    class _FakeSubclipAdapter(_RetrievalOnly):
        id = "fake-sub"
        embedding_dim = 4
        frames_per_window = 4
        subclip_seconds = 2.0

        def encode_window(self, frames, times, context=None):
            return self.encode_windows([frames], [times], [context])[0]

        def encode_windows(self, batch_frames, batch_times, batch_contexts=None):
            out = []
            for frames, times in zip(batch_frames, batch_times):
                t_mid = float(np.mean(times))
                vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) if 10.0 <= t_mid <= 13.0 else np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
                vec = l2_normalize(vec)
                out.append(WindowEncoding(embedding=vec, frame_features=vec[None, :].astype(np.float16),
                                          frame_times=np.array([t_mid], dtype=np.float32)))
            return out

    from app.db.session import get_engine, init_db
    get_engine.cache_clear()
    init_db()
    with ingest_service.session_scope() as s:
        from app.services.catalog import ensure_default_collections
        ensure_default_collections(s)
        s.add(Video(id="vsub", collection="uploads", title="subclip", status="queued"))
        s.commit()

    src = tmp_path / "src.mp4"
    media.make_test_video(src, "sub", duration=20.0, color="0x0a66e0")
    windows = ingest_service.prepare_media("vsub", src)
    assert len(windows) >= 3

    fake = _FakeSubclipAdapter()
    from app.index.factory import get_index
    from app.store.feature_store import FeatureStore
    tf, tt = media.extract_timeline_frames(MediaStore().video_path("vsub"), fps=2.0)
    ingest_service._embed_subclips(
        fake, get_index("fake-sub", "uploads"), FeatureStore(), "fake-sub", "uploads", "subclip",
        "vsub", windows, 20.0, 2.0, tf, tt, MediaStore().video_path("vsub"), None, (0.35, 0.95), 0, len(windows),
    )
    feats, times = localize_service.gather_features("fake-sub", windows)
    assert len(times) >= 9 and float(np.median(np.diff(times))) <= 2.5

    from app.models.base import TextEncoding
    spans, _ = localize_service.localize(fake, "fake-sub", TextEncoding(embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)), windows, 20.0)
    assert spans and 9.0 <= spans[0].start <= 11.0 and 12.0 <= spans[0].end <= 14.5
    get_settings.cache_clear()


def test_wan21_generation_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.db.session import get_engine
    from app.index.factory import reset_index_cache
    from app.main import create_app
    from app.models.registry import reset_registry
    from app.services import generate_service, media

    if not media.ffmpeg_available():
        return

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "gen-data"))
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("MODELS_YAML", str(tmp_path.parent / "tests" / "models.yaml")
                       if (tmp_path.parent / "tests" / "models.yaml").exists()
                       else str(__file__).replace("test_units.py", "models.yaml"))
    monkeypatch.setenv("MOCK_LATENCY", "false")
    get_settings.cache_clear()
    get_engine.cache_clear()
    reset_registry()
    reset_index_cache()

    calls = []

    def fake_wan_runner(prompt, neg, seed, on_step):
        calls.append((prompt, neg, seed))
        on_step(1, 25)
        on_step(25, 25)
        return np.zeros((17, 64, 96, 3), dtype=np.float32)

    generate_service.set_runner_for_tests(fake_wan_runner)
    try:
        app = create_app()
        with TestClient(app) as client:
            bad = client.post("/api/v1/generate", json={"prompt": "hi"})
            assert bad.status_code == 422

            res = client.post("/api/v1/generate", json={"prompt": "a red car driving in a forest", "seed": 42})
            assert res.status_code == 202
            body = res.json()
            gen_id = body["gen_id"]
            assert body["model"] == "wan2.1-t2v-1.3b"
            assert body["quality"] == "standard"
            assert len(calls) == 1 and calls[0][2] == 42

            job = client.get(f"/api/v1/jobs/{body['job_id']}")
            assert job.status_code == 200 and job.json()["status"] == "indexed"

            items = client.get("/api/v1/generate").json()
            assert len(items) == 1 and items[0]["id"] == gen_id and items[0]["status"] == "ready"
            assert items[0]["video_url"].endswith(f"/generate/{gen_id}/video")

            stream_full = client.get(f"/api/v1/generate/{gen_id}/video")
            assert stream_full.status_code == 200 and stream_full.headers["accept-ranges"] == "bytes"
            part = client.get(f"/api/v1/generate/{gen_id}/video", headers={"Range": "bytes=0-63"})
            assert part.status_code == 206 and len(part.content) == 64

            dl = client.get(f"/api/v1/generate/{gen_id}/video?download=true")
            assert dl.status_code == 200 and "attachment;" in dl.headers.get("content-disposition", "")

            thumb = client.get(f"/api/v1/generate/{gen_id}/thumbnail")
            assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"

            saved = client.post(f"/api/v1/generate/{gen_id}/save")
            assert saved.status_code == 202
            assert saved.json()["video_id"].startswith("up_")

            deleted = client.delete(f"/api/v1/generate/{gen_id}")
            assert deleted.status_code == 204
            assert client.get(f"/api/v1/generate/{gen_id}").status_code == 404
    finally:
        generate_service.set_runner_for_tests(None)
        get_settings.cache_clear()
        get_engine.cache_clear()
        reset_registry()
        reset_index_cache()


def test_section_5_1_requirements_contract():
    """Verify measurable system parameters documented in Section 5.1 match code defaults."""
    import yaml
    from pathlib import Path

    from app.config import Settings
    from app.models.local_models import InternVLAdapter, SpartanVLMAdapter
    from app.services import generate_service
    from app.services.spartan_v2 import MIN_COSINE_BY_MODEL

    defaults = Settings()
    assert defaults.max_upload_mb == 1024
    assert defaults.max_upload_seconds == 600
    assert defaults.index_backend == "numpy"
    assert Settings.model_fields["search_rate_per_min"].default == 60
    assert Settings.model_fields["upload_rate_per_hour"].default == 100

    assert SpartanVLMAdapter.subclip_seconds == 2.0
    assert InternVLAdapter.subclip_seconds == 4.0
    assert set(MIN_COSINE_BY_MODEL.keys()) == {"spartan-vlm", "internvl", "clip", "blip", "flamingo"}

    cfg = yaml.safe_load(Path(defaults.models_yaml).read_text(encoding="utf-8"))
    model_ids = [m["id"] for m in cfg["models"]]
    assert model_ids == ["spartan-vlm", "internvl", "blip", "clip", "flamingo"]

    assert generate_service.WAN_MODEL_ID == "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    assert generate_service.STANDARD_WIDTH == 832
    assert generate_service.STANDARD_HEIGHT == 480
    assert generate_service.STANDARD_NUM_FRAMES == 17
    assert generate_service.STANDARD_FPS == 8
    assert generate_service.STANDARD_STEPS == 25
    assert generate_service.STANDARD_GUIDANCE == 5.0
    assert generate_service.STANDARD_SHIFT == 3.0


def test_chroma_index_and_prometheus_and_parquet(tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.db.session import get_engine
    from app.index.chroma_index import ChromaIndex
    from app.index.factory import reset_index_cache
    from app.main import create_app
    from app.models.registry import reset_registry

    tmp_path.mkdir(parents=True, exist_ok=True)
    chroma_dir = tmp_path / "chroma_unit"
    idx = ChromaIndex(chroma_dir, "spartan_vlm__unit")
    vecs = np.eye(3, dtype=np.float32)
    idx.upsert(
        ["w1", "w2", "w3"],
        vecs,
        [{"video_id": "v1"}, {"video_id": "v2"}, {"video_id": "v2"}],
    )
    assert idx.count() == 3
    assert idx.has_ids(["w1", "w2"]) and not idx.has_ids(["w1", "missing"])
    hits = idx.search(np.array([0, 1, 0], dtype=np.float32), k=2)
    assert hits and hits[0][0] == "w2" and hits[0][1] > 0.99
    filtered = idx.search(np.array([1, 0, 0], dtype=np.float32), k=3, filter={"video_id": "v2"})
    assert {h[0] for h in filtered} == {"w2", "w3"}
    idx.delete(["w1"])
    assert ChromaIndex(chroma_dir, "spartan_vlm__unit").count() == 2

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "app-data"))
    monkeypatch.setenv("INDEX_BACKEND", "chroma")
    monkeypatch.setenv("CHROMA_HOST", "")
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("ADMIN_KEY", "unit-admin")
    monkeypatch.setenv("MODELS_YAML", str(__file__).replace("test_units.py", "models.yaml"))
    monkeypatch.setenv("MOCK_LATENCY", "false")
    get_settings.cache_clear()
    get_engine.cache_clear()
    reset_registry()
    reset_index_cache()

    try:
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/api/v1/health").json()
            assert health["status"] == "ok" and health["index_backend"] == "chroma"

            metrics = client.get("/metrics")
            assert metrics.status_code == 200
            assert "spartan_vector_index_vectors" in metrics.text

            exp = client.post("/api/v1/admin/export-parquet", headers={"X-Admin-Key": "unit-admin"})
            assert exp.status_code == 200
            exp_body = exp.json()
            assert set(exp_body.keys()) == {"videos", "windows", "index_manifest"}
            tbl = pq.read_table(exp_body["index_manifest"]["path"])
            assert "backend" in tbl.column_names and tbl.num_rows >= 0
    finally:
        get_settings.cache_clear()
        get_engine.cache_clear()
        reset_registry()
        reset_index_cache()
