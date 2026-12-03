"""The OpenCV pieces shared by the demo and the data collection."""

import time

import cv2

# Pairs of MediaPipe hand landmarks to join with a line.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

MAX_FAILED_READS = 60  # about two seconds without a frame: the camera is gone


def open_camera(index=0, attempts=30):
    """Open the webcam and wait until it delivers frames.

    Returns the capture, or None with a message printed if there is no picture.
    """
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print("Error: cannot open the webcam.")
        return None

    print("Waiting for the camera ...")
    for _ in range(attempts):
        ok, _ = cap.read()
        if ok:
            return cap
        time.sleep(0.1)

    print("Error: the camera delivers no frames. Check the camera permission of "
          "your terminal.")
    cap.release()
    return None


class FrameReader:
    """Reads mirrored frames and notices when the camera stops delivering them."""

    def __init__(self, cap):
        self.cap = cap
        self._failed = 0

    @property
    def lost(self):
        return self._failed >= MAX_FAILED_READS

    def read(self):
        """Return (bgr, rgb) of the next frame, mirrored, or (None, None)."""
        ok, frame = self.cap.read()
        if not ok:
            self._failed += 1
            return None, None
        self._failed = 0
        frame = cv2.flip(frame, 1)
        return frame, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def draw_hands(frame, hands):
    """Draw the landmarks and bones of every detected hand."""
    h, w = frame.shape[:2]
    for landmarks in hands:
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 0, 255), -1)


def draw_header(frame, height):
    """Darken a band at the top of the frame for text."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], height), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
