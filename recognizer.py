"""Turns a stream of per-frame hand features into steady sign readings.

This is the logic of the live demo without the camera, the window and the
voice, so it can be tested with made-up frames:

  - a rolling buffer of the last FRAMES_PER_SIGN frames in which a hand was seen
  - one prediction per frame once the buffer is full
  - a majority vote over the last few predictions
  - a sign counts as recognized once it has been the confident result for
    `hold_seconds` without a break
"""

import collections
from dataclasses import dataclass
from typing import Optional

import numpy as np

import config
from keypoints import flatten_sequence, resample_sequence

NO_HAND = "no_hand"        # no hand in this frame
COLLECTING = "collecting"  # the buffer is still filling
UNSURE = "unsure"          # a prediction below the confidence threshold
HOLDING = "holding"        # a confident prediction that has not lasted long enough yet
CONFIRMED = "confirmed"    # a recognized sign


@dataclass
class Reading:
    status: str
    sign: Optional[str] = None   # the smoothed prediction, if there is one
    confidence: float = 0.0      # the model's current probability for `sign`
    hold_progress: float = 0.0   # 0 to 1, how much of the hold time has passed
    buffer_fill: int = 0
    speak: Optional[str] = None  # set while a recognized sign is still to be said


class StreamingRecognizer:
    def __init__(self, classifier, threshold=None, hold_seconds=None,
                 frames_per_sign=None, sequence_length=None, smoothing_window=None):
        """
        Args:
            classifier: a fitted classifier with `predict_proba`, whose columns
                are the signs of its `classes_`.
        """
        self.classifier = classifier
        self.labels = [str(label) for label in classifier.classes_]
        self.threshold = config.DEMO_CONFIDENCE_THRESHOLD if threshold is None else threshold
        self.hold_seconds = config.DEMO_HOLD_SECONDS if hold_seconds is None else hold_seconds
        self.frames_per_sign = frames_per_sign or config.FRAMES_PER_SIGN
        self.sequence_length = sequence_length or config.SEQUENCE_LENGTH

        self._frames = collections.deque(maxlen=self.frames_per_sign)
        self._votes = collections.deque(maxlen=smoothing_window or config.DEMO_SMOOTHING_WINDOW)
        self._held_sign = None
        self._held_since = 0.0
        self._spoken = None

    def update(self, frame_features, now):
        """Take the features of the next frame, or None if it shows no hand.

        Args:
            now: the time of the frame in seconds, from any steady clock.
        """
        if frame_features is None:
            # A missed detection costs one buffered frame. Only when the buffer
            # has run empty is the hand considered gone and everything forgotten.
            if self._frames:
                self._frames.popleft()
            if not self._frames:
                self._forget()
            return Reading(NO_HAND, buffer_fill=len(self._frames))

        self._frames.append(np.asarray(frame_features, dtype=np.float32))
        if len(self._frames) < self.frames_per_sign:
            return Reading(COLLECTING, buffer_fill=len(self._frames))

        sequence = resample_sequence(list(self._frames), self.sequence_length)
        probabilities = self.classifier.predict_proba(flatten_sequence(sequence)[None, :])[0]
        self._votes.append(self.labels[int(np.argmax(probabilities))])
        sign = self._majority()
        confidence = float(probabilities[self.labels.index(sign)])

        if confidence < self.threshold:
            self._held_sign = None
            return Reading(UNSURE, sign, confidence, buffer_fill=len(self._frames))

        if sign != self._held_sign:
            self._held_sign = sign
            self._held_since = now
        held = now - self._held_since
        if held < self.hold_seconds:
            return Reading(HOLDING, sign, confidence, held / self.hold_seconds,
                           len(self._frames))
        return Reading(CONFIRMED, sign, confidence, 1.0, len(self._frames),
                       speak=sign if sign != self._spoken else None)

    def mark_spoken(self, sign):
        """Call when `sign` was said, so it is not offered again while it is held."""
        self._spoken = sign

    def _majority(self):
        counts = collections.Counter(self._votes)
        most = max(counts.values())
        # Among equally frequent signs the latest prediction wins.
        return next(sign for sign in reversed(self._votes) if counts[sign] == most)

    def _forget(self):
        self._votes.clear()
        self._held_sign = None
        self._spoken = None
