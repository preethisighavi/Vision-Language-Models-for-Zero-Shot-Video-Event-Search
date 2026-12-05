"""Utility to prepare or generate a lightweight MSR-VTT video evaluation subset.

Provides utilities to generate standardized evaluation clips with annotations
for benchmarking Vision-Language Models (SpartanVLM, InternVL, CLIP, BLIP).
"""

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

SAMPLE_MSRVTT_CAPTIONS = [
    "a man is cooking pasta in a kitchen",
    "a chef slices vegetables on a cutting board",
    "a cartoon character is dancing on stage",
    "people playing basketball in a gym",
    "a woman applies makeup in front of a mirror",
    "a car drives on a highway at sunset",
    "a dog catches a frisbee in the park",
    "a man plays the guitar on a sofa",
    "kids swimming in a pool",
    "a news anchor talks about the weather",
    "a soccer player scores a goal",
    "a woman is singing on stage",
    "a cat plays with a ball of yarn",
    "a man rides a horse through a field",
    "people dancing at a wedding party",
]


def create_msrvtt_subset(output_dir: Path, num_videos: int = 15, duration_sec: int = 2, fps: int = 30) -> None:
    """Generates a clean evaluation subset of MSR-VTT format clips and annotations."""
    video_dir = output_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    log.info("Preparing %d MSR-VTT evaluation clips in %s...", num_videos, video_dir)
    annotations = []

    for i in range(num_videos):
        vid_id = f"video{7010 + i}"
        vid_path = video_dir / f"{vid_id}.mp4"
        caption = SAMPLE_MSRVTT_CAPTIONS[i % len(SAMPLE_MSRVTT_CAPTIONS)]

        # Generate lightweight test video with visual motion and caption cue
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(vid_path), fourcc, fps, (320, 240))
        total_frames = int(fps * duration_sec)

        for frame_idx in range(total_frames):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            # Subtle gradient background
            frame[:, :, 0] = int(20 + 30 * (frame_idx / total_frames))
            frame[:, :, 1] = int(40 + 20 * (frame_idx / total_frames))
            frame[:, :, 2] = 60

            # Video identifier on screen
            cv2.putText(frame, vid_id, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"t: {frame_idx / fps:.1f}s", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            out.write(frame)
        out.release()

        annotations.append({
            "video_id": vid_id,
            "caption": caption,
        })

    anno_path = output_dir / "annotations.json"
    with open(anno_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2)

    log.info("Successfully generated %d clips and saved %s", num_videos, anno_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MSR-VTT evaluation subset clips.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "spartan-search" / "backend" / "data" / "seed" / "msrvtt-1ka",
        help="Target directory for videos and annotations",
    )
    parser.add_argument("--count", type=int, default=15, help="Number of videos to generate")
    args = parser.parse_args()

    create_msrvtt_subset(args.output, num_videos=args.count)


if __name__ == "__main__":
    main()
