"""Real-time sign recognition from the webcam.

    python demo.py
    python demo.py --threshold 0.7     # ask for more confidence
    python demo.py --no-voice

Every frame goes through the same steps as a training sample: hand landmarks,
the 126-D frame feature, a buffer of FRAMES_PER_SIGN frames resampled to
SEQUENCE_LENGTH. `recognizer.py` turns the per-frame predictions into steady
readings. Press q to quit.
"""

import argparse
import time

import cv2

import config
import recognizer as rec
from classifiers import load_model
from keypoints import HandKeypointExtractor, normalize_frame
from ui import FrameReader, draw_hands, draw_header, open_camera
from voice import Speaker

GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)


def describe(reading, frames_per_sign):
    """The headline to show for a reading."""
    name = (reading.sign or "").replace("_", " ")
    if reading.status == rec.NO_HAND:
        return "No hand detected"
    if reading.status == rec.COLLECTING:
        return f"Collecting frames... ({reading.buffer_fill}/{frames_per_sign})"
    if reading.status == rec.UNSURE:
        return f"? ({name} {reading.confidence:.0%})"
    if reading.status == rec.HOLDING:
        return f"hold {name}... {reading.hold_progress:.0%}  ({reading.confidence:.0%})"
    return f"{name} ({reading.confidence:.0%})"


def draw_status(frame, reading, text, fps, n_hands, threshold):
    draw_header(frame, 90)
    color = GREEN if reading.confidence >= threshold else ORANGE
    cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.putText(frame,
                f"FPS: {fps:.0f}  Buffer: {reading.buffer_fill}/{config.FRAMES_PER_SIGN}  "
                f"Hands: {n_hands}",
                (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    right = frame.shape[1] - 20
    cv2.rectangle(frame, (right - 200, 30),
                  (right - 200 + int(reading.confidence * 200), 50), color, -1)
    cv2.rectangle(frame, (right - 200, 30), (right, 50), (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser(description="Real-time sign language demo")
    parser.add_argument("--model", default=None,
                        help=f"Path to a trained model (default: {config.MODEL_PATH})")
    parser.add_argument("--threshold", type=float,
                        default=config.DEMO_CONFIDENCE_THRESHOLD,
                        help="Lowest confidence at which a sign is shown and spoken "
                             f"(default: {config.DEMO_CONFIDENCE_THRESHOLD})")
    parser.add_argument("--hold-time", type=float, default=config.DEMO_HOLD_SECONDS,
                        help="Seconds a sign has to stay the confident result before it "
                             f"counts (default: {config.DEMO_HOLD_SECONDS})")
    parser.add_argument("--no-voice", action="store_true",
                        help="Do not speak the recognized signs")
    parser.add_argument("--voice-name", default=None,
                        help="macOS voice, for example Samantha or Daniel (default: system)")
    parser.add_argument("--voice-rate", type=int, default=190,
                        help="Speaking rate in words per minute (default: 190)")
    args = parser.parse_args()

    try:
        saved = load_model(args.model)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1
    print(f"Model: {saved['model']}, trained on {saved['n_samples']} samples")
    print(f"Signs: {', '.join(saved['labels'])}")

    speaker = None if args.no_voice else Speaker(voice=args.voice_name, rate=args.voice_rate)
    if speaker and not speaker.enabled:
        print("Voice: not available on this system, continuing without it.")
    elif speaker:
        print(f"Voice: {speaker.backend}")

    cap = open_camera()
    if cap is None:
        return 1
    reader = FrameReader(cap)
    recognizer = rec.StreamingRecognizer(saved["classifier"], threshold=args.threshold,
                                         hold_seconds=args.hold_time)
    print("Press q to quit.\n")

    with HandKeypointExtractor(static_image_mode=False) as extractor:
        prev_time = time.monotonic()
        while not reader.lost:
            frame, frame_rgb = reader.read()
            if frame is None:
                continue

            hands = extractor.extract_hands(frame_rgb)
            now = time.monotonic()
            reading = recognizer.update(normalize_frame(hands) if hands else None, now)

            if speaker:
                if reading.speak and speaker.speak(reading.speak.replace("_", " ")):
                    recognizer.mark_spoken(reading.speak)
                elif reading.status == rec.NO_HAND and reading.buffer_fill == 0:
                    speaker.reset()  # the hand left: the same sign may be said again

            fps = 1.0 / (now - prev_time) if now > prev_time else 0.0
            prev_time = now

            draw_hands(frame, hands)
            draw_status(frame, reading, describe(reading, config.FRAMES_PER_SIGN),
                        fps, len(hands), args.threshold)
            cv2.imshow("Sign Language Recognizer", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    if reader.lost:
        print("Error: the camera stopped delivering frames.")
    cap.release()
    cv2.destroyAllWindows()
    if speaker:
        speaker.close()
    print("Demo ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
