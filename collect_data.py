"""Record sign samples with the webcam.

    python collect_data.py                        # every sign of the vocabulary
    python collect_data.py --signs hello yes no   # some signs
    python collect_data.py --samples 30           # recordings per sign

SPACE starts a recording: a short countdown, then FRAMES_PER_SIGN frames. The
frames in which a hand was found are resampled to SEQUENCE_LENGTH and saved as
one (SEQUENCE_LENGTH, 126) array in data/raw/{sign}/, the shape that
download_wlasl.py writes and that the demo feeds to the model.
"""

import argparse
import os

import cv2
import numpy as np

import config
from dataset import count_samples, next_sample_index
from keypoints import HandKeypointExtractor, normalize_frame, resample_sequence
from ui import FrameReader, draw_hands, draw_header, open_camera

WINDOW = "Data Collection"
COUNTDOWN_FRAMES = 12  # about 0.4 s at 30 fps


def record_clip(extractor, reader, frames_per_sign):
    """Capture `frames_per_sign` frames after a short countdown.

    Returns a (SEQUENCE_LENGTH, 126) array, or None if a hand was found in too
    few of the frames.
    """
    remaining = COUNTDOWN_FRAMES
    while remaining > 0 and not reader.lost:
        frame, _ = reader.read()
        if frame is None:
            continue
        cv2.putText(frame, f"Recording in... {remaining // 4 + 1}",
                    (frame.shape[1] // 2 - 180, frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(15)
        remaining -= 1

    features = []
    frames_seen = 0
    while frames_seen < frames_per_sign and not reader.lost:
        frame, frame_rgb = reader.read()
        if frame is None:
            continue
        hands = extractor.extract_hands(frame_rgb)
        if hands:
            features.append(normalize_frame(hands))
            draw_hands(frame, hands)
        frames_seen += 1

        cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
        cv2.putText(frame, f"REC  {frames_seen}/{frames_per_sign}",
                    (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)

    if len(features) < max(5, frames_per_sign // 3):
        return None
    return resample_sequence(features, target_length=config.SEQUENCE_LENGTH)


def collect_sign(sign, extractor, reader, num_samples, frames_per_sign, save_dir):
    """Record samples of one sign. Returns ('done' | 'skip' | 'quit', number saved)."""
    sign_dir = os.path.join(save_dir, sign)
    os.makedirs(sign_dir, exist_ok=True)
    on_disk = count_samples(save_dir)[sign]
    display = sign.replace("_", " ")
    saved = 0

    while saved < num_samples:
        if reader.lost:
            return "quit", saved
        frame, frame_rgb = reader.read()
        if frame is None:
            continue
        hands = extractor.extract_hands(frame_rgb)
        draw_hands(frame, hands)

        draw_header(frame, 100)
        cv2.putText(frame, f"Sign: {display}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(frame, f"Saved: {saved}/{num_samples}  (on disk: {on_disk + saved})",
                    (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        if hands:
            seen = "2 hands" if len(hands) > 1 else "1 hand"
            cv2.putText(frame, f"{seen}  -  SPACE=record  S=skip  Q=quit",
                        (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "Show your hand!  S=skip  Q=quit",
                        (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            return "quit", saved
        if key == ord("s"):
            return "skip", saved
        if key == ord(" ") and hands:
            sequence = record_clip(extractor, reader, frames_per_sign)
            if sequence is None:
                print(f"  [{display}] dropped: the hand was lost during the recording")
                continue
            name = f"sample_{next_sample_index(sign_dir):04d}.npy"
            np.save(os.path.join(sign_dir, name), sequence)
            saved += 1
            print(f"  [{display}] {saved}/{num_samples} saved")

    return "done", saved


def main():
    parser = argparse.ArgumentParser(description="Record sign samples with the webcam")
    parser.add_argument("--signs", nargs="+", default=None,
                        help="Signs to record (default: the whole vocabulary)")
    parser.add_argument("--samples", type=int, default=config.SAMPLES_PER_SIGN,
                        help=f"Recordings per sign (default: {config.SAMPLES_PER_SIGN})")
    parser.add_argument("--frames", type=int, default=config.FRAMES_PER_SIGN,
                        help=f"Frames per recording (default: {config.FRAMES_PER_SIGN})")
    args = parser.parse_args()

    signs = args.signs or config.VOCABULARY
    unknown = [sign for sign in signs if sign not in config.VOCABULARY]
    if unknown:
        print(f"Error: not in the vocabulary of config.py: {', '.join(unknown)}")
        return 1

    cap = open_camera()
    if cap is None:
        return 1
    reader = FrameReader(cap)

    print(f"\nSigns: {', '.join(signs)}")
    print(f"Recordings per sign: {args.samples}")
    print("\nControls:")
    print("  SPACE  start a recording (short countdown, then capture)")
    print("  S      skip to the next sign")
    print("  Q      quit\n")

    with HandKeypointExtractor(static_image_mode=False) as extractor:
        for i, sign in enumerate(signs, start=1):
            print(f"[{i}/{len(signs)}] {sign}")
            status, count = collect_sign(sign, extractor, reader, args.samples,
                                         args.frames, config.RAW_DIR)
            if status == "quit":
                print(f"Stopped after {count} recording(s) of '{sign}'.")
                break
            print(f"  {'Skipped' if status == 'skip' else 'Done with'} '{sign}' "
                  f"({count} recorded)")

    if reader.lost:
        print("Error: the camera stopped delivering frames.")
    cap.release()
    cv2.destroyAllWindows()

    counts = count_samples()
    print("\nSamples on disk")
    for sign in config.VOCABULARY:
        print(f"  {sign:12s} {counts[sign]}")
    print(f"  {'total':12s} {sum(counts.values())}")
    print("\nNext: python train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
