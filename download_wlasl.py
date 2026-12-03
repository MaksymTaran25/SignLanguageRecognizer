"""Download the WLASL clips of the vocabulary and extract samples from them.

    python download_wlasl.py                  # download, then extract
    python download_wlasl.py --download-only
    python download_wlasl.py --extract-only   # from the clips already on disk

WLASL (https://github.com/dxli94/WLASL) lists, for every sign, video clips of
several signers. Most are hosted on sites that have removed them since, so
expect a handful of clips per sign. They are useful as a test on people other
than yourself. Read the terms of WLASL before using its clips.

Needs yt-dlp (it is in requirements.txt).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request

import cv2
import numpy as np

import config
from dataset import SAMPLE_SHAPE, count_samples
from keypoints import HandKeypointExtractor, normalize_frame, resample_sequence

WLASL_JSON_URL = ("https://raw.githubusercontent.com/dxli94/WLASL/master/"
                  "start_kit/WLASL_v0.3.json")
WLASL_JSON_PATH = os.path.join(config.DATA_DIR, "WLASL_v0.3.json")
VIDEO_DIR = os.path.join(config.DATA_DIR, "videos")

# Frames read from a clip. More than a sample holds, because not every frame
# shows a hand the detector finds.
FRAMES_PER_CLIP = max(config.FRAMES_PER_SIGN, config.SEQUENCE_LENGTH * 2)


def gloss_of(sign):
    """The name WLASL uses for a sign of the vocabulary."""
    return sign.replace("_", " ").lower()


def yt_dlp_command():
    """How to start yt-dlp: the program on PATH, or the module of this Python."""
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    return [sys.executable, "-m", "yt_dlp"]


def download_json():
    """Download the WLASL annotation file if it is not there yet."""
    if os.path.exists(WLASL_JSON_PATH):
        return
    os.makedirs(config.DATA_DIR, exist_ok=True)
    print("Downloading the WLASL annotations ...")
    urllib.request.urlretrieve(WLASL_JSON_URL, WLASL_JSON_PATH)
    print(f"Saved to {WLASL_JSON_PATH}")


def load_annotations():
    """Return {sign: WLASL entry} for the signs of the vocabulary."""
    with open(WLASL_JSON_PATH) as f:
        entries = {entry["gloss"].lower(): entry for entry in json.load(f)}

    subset = {}
    for sign in config.VOCABULARY:
        entry = entries.get(gloss_of(sign))
        if entry is None:
            print(f"  '{gloss_of(sign)}' is not in WLASL")
            continue
        subset[sign] = entry
        print(f"  {sign}: {len(entry.get('instances', []))} clips listed")
    return subset


def download_videos(subset):
    """Download the clips of every sign with yt-dlp. Clips on disk are kept."""
    os.makedirs(VIDEO_DIR, exist_ok=True)
    yt_dlp = yt_dlp_command()
    downloaded = 0

    for sign, entry in subset.items():
        sign_dir = os.path.join(VIDEO_DIR, sign)
        os.makedirs(sign_dir, exist_ok=True)
        instances = entry.get("instances", [])
        print(f"\n{sign}: {len(instances)} clips listed")

        for inst in instances:
            video_id = inst.get("video_id", "")
            url = inst.get("url", "") or (f"https://www.youtube.com/watch?v={video_id}"
                                          if video_id else "")
            instance_id = inst.get("instance_id", 0)
            output_path = os.path.join(sign_dir, f"{instance_id}.mp4")
            if not url or os.path.exists(output_path):
                continue

            try:
                result = subprocess.run(
                    yt_dlp + [
                        "--quiet", "--no-warnings",
                        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                        "-o", output_path,
                        "--socket-timeout", "10",
                        "--retries", "2",
                        url,
                    ],
                    capture_output=True, text=True, timeout=60,
                )
            except (subprocess.TimeoutExpired, OSError) as error:
                print(f"  clip {instance_id} failed: {error}")
                continue
            if result.returncode == 0 and os.path.exists(output_path):
                downloaded += 1
                print(f"  clip {instance_id} downloaded")

    print(f"\nClips downloaded: {downloaded}")


def has_sample_shape(path):
    try:
        return np.load(path).shape == SAMPLE_SHAPE
    except (OSError, ValueError, EOFError):
        return False


def extract_sequence(extractor, video_path, frame_start=1, frame_end=-1):
    """Turn the signing part of one clip into a (SEQUENCE_LENGTH, 126) sample.

    `frame_start` and `frame_end` are the 1-based bounds WLASL gives for the
    sign inside the clip (-1 for "to the end"). Frames are mirrored first, so a
    clip looks the way the mirrored webcam picture does and the hands land in
    the same slots.

    Returns None if the clip cannot be read or shows a hand in too few frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_start = max(frame_start, 1)
        if frame_end == -1 or frame_end > total_frames:
            frame_end = total_frames
        if frame_end - frame_start + 1 < 3:
            return None

        features = []
        for idx in np.linspace(frame_start - 1, frame_end - 1, FRAMES_PER_CLIP, dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            frame_rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            hands = extractor.extract_hands(frame_rgb)
            if hands:
                features.append(normalize_frame(hands))
    finally:
        cap.release()

    if len(features) < max(5, config.SEQUENCE_LENGTH // 2):
        return None
    return resample_sequence(features, target_length=config.SEQUENCE_LENGTH)


def extract_samples(subset):
    """Extract one sample per downloaded clip into data/raw/{sign}/."""
    with HandKeypointExtractor(static_image_mode=True) as extractor:
        for sign, entry in subset.items():
            video_dir = os.path.join(VIDEO_DIR, sign)
            if not os.path.isdir(video_dir):
                print(f"  {sign}: no clips on disk")
                continue
            output_dir = os.path.join(config.RAW_DIR, sign)
            os.makedirs(output_dir, exist_ok=True)

            instances = {str(inst.get("instance_id", 0)): inst
                         for inst in entry.get("instances", [])}
            videos = sorted(f for f in os.listdir(video_dir) if f.endswith(".mp4"))
            extracted = 0
            for video_file in videos:
                instance_id = video_file[:-len(".mp4")]
                # No leading zeros in the name: that is how dataset.py tells
                # these samples from webcam recordings.
                output_path = os.path.join(output_dir, f"sample_{instance_id}.npy")
                if os.path.exists(output_path) and has_sample_shape(output_path):
                    extracted += 1
                    continue

                inst = instances.get(instance_id, {})
                sequence = extract_sequence(extractor, os.path.join(video_dir, video_file),
                                            inst.get("frame_start", 1),
                                            inst.get("frame_end", -1))
                if sequence is not None:
                    np.save(output_path, sequence.astype(np.float32))
                    extracted += 1
            print(f"  {sign}: {extracted} sample(s) from {len(videos)} clip(s)")


def main():
    parser = argparse.ArgumentParser(
        description="Download the WLASL clips of the vocabulary and extract samples")
    parser.add_argument("--download-only", action="store_true",
                        help="Download the clips, do not extract samples")
    parser.add_argument("--extract-only", action="store_true",
                        help="Extract samples from the clips already on disk")
    args = parser.parse_args()

    download_json()
    subset = load_annotations()
    if not args.extract_only:
        download_videos(subset)
    if not args.download_only:
        print("\nExtracting samples ...")
        extract_samples(subset)

    counts = count_samples()
    print("\nSamples on disk (webcam recordings included)")
    for sign in config.VOCABULARY:
        print(f"  {sign:12s} {counts[sign]}")
    print(f"  {'total':12s} {sum(counts.values())}")


if __name__ == "__main__":
    main()
