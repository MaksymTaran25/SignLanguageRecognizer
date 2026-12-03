import numpy as np
import pytest

import config
import recognizer as rec
from recognizer import StreamingRecognizer

FRAMES = config.FRAMES_PER_SIGN


class ScriptedClassifier:
    """Reads its answer off the frames: the probabilities are the first values
    of the newest frame of the sequence."""

    classes_ = np.array(["drink", "no", "yes"])

    def predict_proba(self, features):
        last_frame = features[0].reshape(config.SEQUENCE_LENGTH, -1)[-1]
        return np.array([last_frame[:3]])


def frame(drink=0.0, no=0.0, yes=0.0):
    features = np.zeros(config.FRAME_FEATURE_DIM, dtype=np.float32)
    features[:3] = (drink, no, yes)
    return features


YES = frame(yes=0.9, no=0.1)
NO = frame(no=0.8, yes=0.2)
VAGUE = frame(yes=0.4, no=0.35, drink=0.25)


@pytest.fixture
def recognizer():
    return StreamingRecognizer(ScriptedClassifier(), threshold=0.55, hold_seconds=1.0)


class Clock:
    """Feeds frames at 30 frames per second."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.now = 0.0

    def feed(self, features, count=1):
        reading = None
        for _ in range(count):
            self.now += 1 / 30
            reading = self.recognizer.update(features, self.now)
        return reading


def test_nothing_is_predicted_until_the_buffer_is_full(recognizer):
    clock = Clock(recognizer)
    for n in range(1, FRAMES):
        reading = clock.feed(YES)
        assert reading.status == rec.COLLECTING and reading.buffer_fill == n
        assert reading.sign is None and reading.confidence == 0.0
    assert clock.feed(YES).status == rec.HOLDING


def test_a_sign_counts_only_after_it_was_held_long_enough(recognizer):
    clock = Clock(recognizer)
    reading = clock.feed(YES, FRAMES)
    assert (reading.status, reading.sign) == (rec.HOLDING, "yes")
    assert reading.confidence == pytest.approx(0.9)
    assert reading.speak is None

    reading = clock.feed(YES, 15)  # half a second
    assert reading.status == rec.HOLDING and 0.4 < reading.hold_progress < 0.6

    reading = clock.feed(YES, 20)
    assert reading.status == rec.CONFIRMED and reading.speak == "yes"


def test_a_sign_is_offered_until_it_was_said_and_then_not_again(recognizer):
    clock = Clock(recognizer)
    assert clock.feed(YES, FRAMES + 35).speak == "yes"
    assert clock.feed(YES).speak == "yes"  # the speaker was busy: still offered

    recognizer.mark_spoken("yes")
    reading = clock.feed(YES, 60)
    assert reading.status == rec.CONFIRMED and reading.speak is None


def test_an_unsure_prediction_is_shown_as_such_and_restarts_the_hold(recognizer):
    clock = Clock(recognizer)
    clock.feed(YES, FRAMES + 20)
    reading = clock.feed(VAGUE, 10)
    assert reading.status == rec.UNSURE and reading.sign == "yes"
    assert reading.confidence == pytest.approx(0.4)

    reading = clock.feed(YES, 20)  # confident again, but the second has to start over
    assert reading.status == rec.HOLDING
    assert clock.feed(YES, 15).status == rec.CONFIRMED


def test_the_confidence_shown_belongs_to_the_sign_shown(recognizer):
    clock = Clock(recognizer)
    clock.feed(YES, FRAMES + 4)
    # One frame that looks like "no": the vote still says "yes", and the
    # confidence must be that of "yes" in this frame, not the 0.8 of "no".
    reading = clock.feed(NO)
    assert reading.sign == "yes"
    assert reading.confidence == pytest.approx(0.2)
    assert reading.status == rec.UNSURE


def test_the_vote_follows_a_change_of_sign_and_a_tie_goes_to_the_newer(recognizer):
    clock = Clock(recognizer)
    clock.feed(YES, FRAMES + 3)                   # votes: yes x4
    assert clock.feed(NO, 2).sign == "yes"        # yes x3, no x2
    assert clock.feed(NO).sign == "no"            # yes x2, no x3

    fresh = StreamingRecognizer(ScriptedClassifier(), smoothing_window=4)
    clock = Clock(fresh)
    clock.feed(YES, FRAMES + 1)                   # votes: yes x2
    assert clock.feed(NO, 2).sign == "no"         # yes x2, no x2: the newer one


def test_a_second_sign_is_said_and_the_first_can_be_said_again_after_it(recognizer):
    clock = Clock(recognizer)
    assert clock.feed(YES, FRAMES + 35).speak == "yes"
    recognizer.mark_spoken("yes")

    reading = clock.feed(NO, 45)
    assert reading.status == rec.CONFIRMED and reading.speak == "no"
    recognizer.mark_spoken("no")

    assert clock.feed(YES, 45).speak == "yes"


def test_a_missed_detection_does_not_make_the_sign_be_said_twice(recognizer):
    clock = Clock(recognizer)
    clock.feed(YES, FRAMES + 35)
    recognizer.mark_spoken("yes")

    reading = clock.feed(None, 3)  # the detector loses the hand for three frames
    assert reading.status == rec.NO_HAND and reading.buffer_fill == FRAMES - 3

    assert clock.feed(YES, 2).status == rec.COLLECTING
    reading = clock.feed(YES, 60)
    assert reading.status == rec.CONFIRMED and reading.speak is None


def test_after_the_hand_has_left_the_same_sign_is_said_again(recognizer):
    clock = Clock(recognizer)
    clock.feed(YES, FRAMES + 35)
    recognizer.mark_spoken("yes")

    reading = clock.feed(None, FRAMES)
    assert reading.status == rec.NO_HAND and reading.buffer_fill == 0

    assert clock.feed(YES, FRAMES).status == rec.HOLDING
    assert clock.feed(YES, 35).speak == "yes"


def test_frames_without_a_hand_before_any_hand_are_harmless(recognizer):
    clock = Clock(recognizer)
    reading = clock.feed(None, 5)
    assert reading.status == rec.NO_HAND and reading.buffer_fill == 0
    assert clock.feed(YES).buffer_fill == 1


def test_defaults_come_from_the_config():
    recognizer = StreamingRecognizer(ScriptedClassifier())
    assert recognizer.threshold == config.DEMO_CONFIDENCE_THRESHOLD
    assert recognizer.hold_seconds == config.DEMO_HOLD_SECONDS
    assert recognizer.labels == ["drink", "no", "yes"]
