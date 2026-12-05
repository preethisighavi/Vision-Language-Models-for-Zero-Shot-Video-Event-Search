"""
Step 1: Pull OpenVid-1M (>300 clips), MSVD, and MSR-VTT video datasets from Hugging Face
into datasets_v2/ with verified captions and unified manifest.jsonl.
"""

import csv
import json
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List

from huggingface_hub import hf_hub_download


def pull_openvid(out_root: Path, target_clips: int = 400) -> List[Dict]:
    print("\n=== [1/3] Pulling OpenVid-1M (target >300 clips) ===")
    out_dir = out_root / "openvid"
    clips_dir = out_dir / "videos"
    clips_dir.mkdir(parents=True, exist_ok=True)

    csv_path = hf_hub_download(
        repo_id="nkp37/OpenVid-1M",
        filename="data/train/OpenVid-1M.csv",
        repo_type="dataset",
    )
    print(f"[OpenVid] Loaded caption CSV: {csv_path}")

    # Build filename -> caption lookup
    caption_map: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid_name = row.get("video", "").strip()
            cap = row.get("caption", "").strip()
            if vid_name and cap:
                caption_map[Path(vid_name).name] = cap

    print(f"[OpenVid] Indexed {len(caption_map):,} captions. Downloading OpenVid_part1.zip...")
    zip_path = hf_hub_download(
        repo_id="nkp37/OpenVid-1M",
        filename="OpenVid_part1.zip",
        repo_type="dataset",
    )

    records = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".mp4", ".webm", ".mov"))]
        print(f"[OpenVid] Found {len(members):,} video entries in OpenVid_part1.zip. Extracting {target_clips}...")
        for m in members:
            fname = Path(m).name
            cap = caption_map.get(fname)
            if not cap:
                continue
            dest = clips_dir / fname
            if not dest.exists():
                with zf.open(m) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            records.append({
                "dataset": "openvid-1m",
                "id": Path(fname).stem,
                "video_path": str(dest),
                "caption": cap,
            })
            if len(records) >= target_clips:
                break

    print(f"[OpenVid] Extracted {len(records)} captioned video clips -> {clips_dir}")
    return records


def pull_msvd(out_root: Path, max_clips: int = 500) -> List[Dict]:
    print("\n=== [2/3] Pulling MSVD ===")
    out_dir = out_root / "msvd"
    clips_dir = out_dir / "videos"
    clips_dir.mkdir(parents=True, exist_ok=True)

    cap_path = hf_hub_download(
        repo_id="Blazewild/MSVD_yt_videos",
        filename="MSVD_yt_videos/MSVD_caption.json",
        repo_type="dataset",
    )
    with open(cap_path, "r", encoding="utf-8") as f:
        raw_caps = json.load(f)

    # Parse MSVD_caption.json structure (top-level keys: metadata, train, test, val)
    cap_map: Dict[str, str] = {}
    if isinstance(raw_caps, dict):
        for split_key, split_val in raw_caps.items():
            if isinstance(split_val, list):
                for item in split_val:
                    if isinstance(item, dict):
                        vid = item.get("video_id") or item.get("video") or item.get("id")
                        cap = item.get("sentence") or item.get("caption")
                        if vid and cap and str(vid) not in cap_map:
                            cap_map[str(vid)] = str(cap)
            elif isinstance(split_val, dict):
                for vid, cap in split_val.items():
                    if isinstance(cap, list) and cap:
                        cap_map[str(vid)] = str(cap[0])
                    elif isinstance(cap, str):
                        cap_map[str(vid)] = cap

    tar_path = hf_hub_download(
        repo_id="Blazewild/MSVD_yt_videos",
        filename="MSVD_yt_videos/YouTubeClips.tar",
        repo_type="dataset",
    )

    records = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.lower().endswith((".avi", ".mp4")):
                continue
            fname = Path(member.name).name
            stem = Path(fname).stem
            cap = cap_map.get(stem) or cap_map.get(fname)
            if not cap:
                continue
            dest = clips_dir / fname
            if not dest.exists():
                f_obj = tf.extractfile(member)
                if f_obj is not None:
                    with open(dest, "wb") as dst:
                        shutil.copyfileobj(f_obj, dst)
            records.append({
                "dataset": "msvd",
                "id": stem,
                "video_path": str(dest),
                "caption": cap,
            })
            if len(records) >= max_clips:
                break

    print(f"[MSVD] Extracted {len(records)} captioned video clips -> {clips_dir}")
    return records


def pull_msrvtt(out_root: Path, max_clips: int = 500) -> List[Dict]:
    print("\n=== [3/3] Pulling MSR-VTT ===")
    out_dir = out_root / "msrvtt"
    clips_dir = out_dir / "videos"
    clips_dir.mkdir(parents=True, exist_ok=True)

    train_json = hf_hub_download(
        repo_id="friedrichor/MSR-VTT",
        filename="msrvtt_train_7k.json",
        repo_type="dataset",
    )
    with open(train_json, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    cap_map: Dict[str, str] = {}
    if isinstance(raw_items, list):
        for item in raw_items:
            vid = item.get("video_id") or item.get("video")
            cap = item.get("caption")
            if isinstance(cap, list) and cap:
                cap = cap[0]
            if vid and cap:
                cap_map[Path(str(vid)).stem] = str(cap)

    zip_path = hf_hub_download(
        repo_id="friedrichor/MSR-VTT",
        filename="MSRVTT_Videos.zip",
        repo_type="dataset",
    )

    records = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in zf.namelist():
            if not m.lower().endswith((".mp4", ".avi")):
                continue
            fname = Path(m).name
            stem = Path(fname).stem
            cap = cap_map.get(stem)
            if not cap:
                continue
            dest = clips_dir / fname
            if not dest.exists():
                with zf.open(m) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            records.append({
                "dataset": "msr-vtt",
                "id": stem,
                "video_path": str(dest),
                "caption": cap,
            })
            if len(records) >= max_clips:
                break

    print(f"[MSR-VTT] Extracted {len(records)} captioned video clips -> {clips_dir}")
    return records


def main():
    out_root = Path("datasets_v2")
    out_root.mkdir(parents=True, exist_ok=True)

    r_openvid = pull_openvid(out_root, target_clips=400)
    r_msvd = pull_msvd(out_root, max_clips=500)
    r_msrvtt = pull_msrvtt(out_root, max_clips=500)

    all_records = r_openvid + r_msvd + r_msrvtt
    manifest_path = out_root / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    print("\n" + "=" * 60)
    print("DATASET PULL COMPLETE!")
    print(f"  OpenVid-1M : {len(r_openvid)} clips")
    print(f"  MSVD       : {len(r_msvd)} clips")
    print(f"  MSR-VTT    : {len(r_msrvtt)} clips")
    print(f"  Total      : {len(all_records)} clips -> {manifest_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
