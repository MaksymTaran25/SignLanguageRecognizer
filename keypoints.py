"""Hand keypoint extraction and normalization.

A frame becomes a 126-D vector: up to 2 hands x 21 landmarks x 3 coordinates.
Hands are slotted by their position in the image (leftmost hand in slot 0), and
slot 1 is zero-filled when only one hand is visible. Both hands are expressed in
one shared frame of reference, so their position relative to each other survives
normalization. That is what tells two-handed signs such as 'help' and 'want' apart.

Every recorded sample was produced by `normalize_frame`, so changing what it
returns means recording the samples again.
"""

import os
import urllib.request

import numpy as np

import config

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(config.MODELS_DIR, "hand_landmarker.task")

WRIST = 0
MIDDLE_MCP = 9


def _ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    print(f"Downloading the hand landmarker model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


class HandKeypointExtractor:
    """Finds up to two hands in an RGB frame with MediaPipe.

    MediaPipe is imported here and not at module level, so the pure functions
    below can be used, and tested, without it.
    """

    def __init__(self, static_image_mode=True, max_num_hands=config.MAX_HANDS,
                 min_detection_confidence=0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )

        _ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE if static_image_mode else RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
        )
        self._mp = mp
        self.landmarker = HandLandmarker.create_from_options(options)
        self.static_image_mode = static_image_mode
        self._frame_ts = 0

    def extract_hands(self, frame_rgb):
        """Return one (21, 3) landmark array per detected hand, in no fixed order."""
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        if self.static_image_mode:
            results = self.landmarker.detect(image)
        else:
            self._frame_ts += 33  # video mode wants increasing timestamps (ms)
            results = self.landmarker.detect_for_video(image, self._frame_ts)

        if not results.hand_landmarks:
            return []
        return [np.array([[lm.x, lm.y, lm.z] for lm in hand])
                for hand in results.hand_landmarks]

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _sort_hands_by_x(hands):
    """Order hands left to right by the mean x of their landmarks."""
    return sorted(hands, key=lambda h: float(np.mean(h[:, 0])))


def normalize_frame(hands):
    """Build the 126-D feature of one frame.

    Args:
        hands: list of (21, 3) arrays, one per detected hand.

    Returns:
        np.ndarray of shape (126,). Slot 0 holds the leftmost hand, or the only
        one. Slot 1 holds the other hand, or zeros. Both are relative to the
        wrist of the slot-0 hand and divided by that hand's wrist to middle
        knuckle distance, which removes position in the image and distance
        from the camera.
    """
    if not hands:
        return np.zeros(config.FRAME_FEATURE_DIM, dtype=np.float32)

    hands = _sort_hands_by_x(hands)[:config.MAX_HANDS]
    primary = hands[0]
    origin = primary[WRIST]
    scale = float(np.linalg.norm(primary[MIDDLE_MCP] - origin))
    if scale < 1e-6:
        scale = 1.0

    slots = []
    for i in range(config.MAX_HANDS):
        if i < len(hands):
            slots.append((hands[i] - origin) / scale)
        else:
            slots.append(np.zeros((config.LANDMARKS_PER_HAND,
                                   config.COORDS_PER_LANDMARK)))
    return np.concatenate(slots, axis=0).flatten().astype(np.float32)


def resample_sequence(frames, target_length=None):
    """Pick `target_length` evenly spaced frames from a list of frame features.

    A list shorter than `target_length` repeats frames to fill it.

    Args:
        frames: list of (126,) arrays. May be empty.
        target_length: defaults to config.SEQUENCE_LENGTH.

    Returns:
        np.ndarray of shape (target_length, 126), or None if `frames` is empty.
    """
    if target_length is None:
        target_length = config.SEQUENCE_LENGTH
    if len(frames) == 0:
        return None

    arr = np.stack(frames, axis=0).astype(np.float32)
    n = arr.shape[0]
    if n == target_length:
        return arr

    idx = np.linspace(0, n - 1, num=target_length)
    idx = np.clip(np.round(idx).astype(int), 0, n - 1)
    return arr[idx]


def flatten_sequence(seq):
    """Flatten a (T, 126) sequence into the 1-D vector the classifier takes."""
    return np.asarray(seq).reshape(-1).astype(np.float32)
