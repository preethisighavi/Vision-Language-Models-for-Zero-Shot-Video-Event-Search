# Chapter 6 evidence and current system check — 4 December 2026

This note records the evidence behind the final report's system evaluation. The report itself uses standalone prose and image addresses. No application code was changed during this check.

## Model retrieval records

The saved five-model MSVD comparison uses a 670-video gallery. Its Recall@1 / Recall@5 / Recall@10 results are: CLIP fine-tuned 36.64 / 67.92 / 78.67; BLIP fine-tuned 40.01 / 68.93 / 78.03; Flamingo-inspired 28.56 / 60.68 / 73.62; Spartan-VLM 38.66 / 69.40 / 79.85; and adapted InternVL2-labelled 65.82 / 91.04 / 95.67. CLIP and Flamingo used 27,763 caption queries, BLIP used 24,033, and Spartan-VLM and InternVL2 used 670. The different query sets prevent a controlled five-model ranking. The InternVL2-labelled result duplicates InternVideo2-CLIP records; an independent InternVL checkpoint evaluation has not been confirmed.

For the recorded MSR-VTT 1,000-video transfer runs, Recall@1 was CLIP 34.00, BLIP baseline/fine-tuned 31.41/33.82, Flamingo-inspired 11.90, Spartan-VLM 21.60, and adapted InternVL2-labelled 42.00. Retrieval labels identify the target video, not labelled event start and end times.

## Shared temporal-localization test

The saved [`temporal_grounding_results.json`](../../results/temporal_grounding_results.json) records a separate adapter-level timestamp test of all five current application model choices. Each model received the same nine videos, 48 positive event descriptions, and 18 absent-event descriptions. Eight videos were assembled from MSVD and MSR-VTT clips; the 40 positive event boundaries are known from the joins. In the 335-second natural video, eight event intervals were manually labelled by reviewing timestamped frames. The first predicted interval was compared with the correct interval using intersection over union (IoU). The table keeps the constructed and natural-video results separate. The evaluation script calls `encode_text`, `localize`, and `clean_spans` directly. It does not call `run_search`, so it bypasses query expansion, vector ranking, and result filtering in the user-facing search path.

| Application model | Stitched mIoU (40) | Stitched R@1, IoU ≥ 0.5 | Natural mIoU (8) | Natural R@1, IoU ≥ 0.5 |
| --- | ---: | ---: | ---: | ---: |
| CLIP | 0.5921 | 57.5% | 0.0612 | 0% |
| BLIP | 0.5229 | 50.0% | 0.0376 | 0% |
| Flamingo | 0.0329 | 0% | 0.0000 | 0% |
| Spartan-VLM | 0.5872 | 65.0% | 0.0888 | 12.5% |
| `internvl` option (InternVideo2-CLIP export) | 0.7467 | 90.0% | 0.2429 | 25.0% |

The saved record includes one event with its labelled interval, each model's predicted interval, and IoU. It retains aggregate results for the full test, but not every per-query prediction. On the manually labelled natural video, none of the five model choices met the Section 5.1 targets of mIoU ≥ 0.45 and Recall@1 at IoU 0.5 ≥ 50%. This internal test measures the localization adapters on a limited eight-event natural-video sample; full-search timestamp accuracy remains unmeasured.

## Automated system checks

The backend test command was `python3 -m pytest -q -p no:cacheprovider` in `spartan-search/backend`, with pytest supplied from the locally cached package because it was not installed in the active Python environment. It finished with **26 passes and 1 failure**. The failure is `test_section_5_1_requirements_contract`: the shared fixture in `tests/conftest.py` sets `SEARCH_RATE_PER_MIN=100000` and `UPLOAD_RATE_PER_HOUR=1000`, while the test expects the declared defaults of 60 and 100. A separate settings import confirmed those declared defaults. The API fixtures use mock model adapters, and the generation test uses a fake Wan runner.

Frontend `npm test` passed **17/17** checks, `npm run typecheck` passed, and `npm run build` completed. The backend, frontend, and bundled dependency versions were not reproduced from a clean deployment environment.

## Actual checkpoint and media checks

The live checks used current source and a copied data directory under `/private/tmp/data298b_live_check`, leaving the application data untouched. The existing 335-second uploaded video was searched with the real Spartan-VLM checkpoint. A car-tire query returned three candidate spans; its first request took about 4.2 seconds including model loading and a second request about 29 milliseconds. Those spans were not scored against labelled event boundaries.

A saved 2.12-second car video was uploaded in the isolated copy, indexed with Spartan-VLM, and streamed with a 206 partial-content response. The same video was indexed with the actual CLIP, BLIP, Flamingo-inspired, and current `internvl` adapters. For a matching car query and an unrelated boat query, respectively: Spartan-VLM, CLIP, BLIP, and the `internvl` option returned **one span / zero spans**. Flamingo-inspired returned **zero spans / one span**. Its exact positive query had a raw similarity score of about 0.57 but the localization path removed the result, whereas the unrelated query returned a span. This is one functional example, not a general accuracy estimate. The current `internvl` adapter loads an InternVideo2-CLIP ONNX export.

For the saved generated video, the generation record reports 209.4 seconds. `ffprobe` verified H.264, 832 × 480, 17 frames, 8 fps, and 2.125 seconds. Its video endpoint returned 206 with the requested 1,024-byte range. A fresh Wan 2.1 pipeline loaded locally on CPU, and a new request entered the 25-step denoising loop. It reached 6/25 steps before the isolated check's 360-second time limit. The interrupted job stayed marked as generating at 36% when the browser page was opened, so recovery after worker loss needs a check. Thus a new end-to-end generation on this machine was **not** verified.

A browser check showed the matching car search result in a looping video player. The Generate page displayed the saved video, and pressing Play advanced the HTML video with a loaded 2.125-second duration. The pages were visually inspected; the layout was readable in the browser viewport. The local development servers were stopped after the check.

The single-clip search check recorded one BLIP search-function time of 566 ms and one Flamingo time of 1,763 ms. These observations do not establish the 500 ms response target. A final speed evaluation needs fixed videos and queries, cold and warm runs, retained per-request timings, and median and 95th-percentile summaries. The shared timestamp test above uses labelled start/end boundaries; its natural-video sample should be expanded, and every per-query prediction and IoU should be retained.

## Issues to address after code-change approval

1. Correct the test fixture/default expectation conflict.
2. Investigate Flamingo's positive-query rejection and unrelated-query match on the real short clip.
3. Clarify the `internvl` model label or load a genuinely independent InternVL checkpoint.
4. Run the existing labelled events through the complete `run_search` path, retain per-query predictions and IoU, then expand the natural-video timestamp set. Run a separate controlled end-to-end latency study.
5. Validate a complete fresh Wan generation in a suitable environment; the current CPU-only run was stopped after six denoising steps. Recover or fail jobs whose worker exits before completion.
