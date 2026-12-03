import numpy as np

import config
from keypoints import MIDDLE_MCP, WRIST, flatten_sequence, normalize_frame, resample_sequence


def random_hand(seed, x_offset=0.0):
    hand = np.random.RandomState(seed).uniform(0.2, 0.4, size=(21, 3))
    hand[:, 0] += x_offset
    return hand


def slots(features):
    return features.reshape(config.MAX_HANDS, config.LANDMARKS_PER_HAND, 3)


def test_one_hand_sits_at_the_origin_with_unit_scale():
    features = normalize_frame([random_hand(0)])

    assert features.shape == (config.FRAME_FEATURE_DIM,)
    assert features.dtype == np.float32
    first, second = slots(features)
    assert np.allclose(first[WRIST], 0)
    assert np.isclose(np.linalg.norm(first[MIDDLE_MCP]), 1.0, atol=1e-5)
    assert np.all(second == 0)


def test_position_and_size_in_the_image_do_not_matter():
    hand = random_hand(1)
    moved_and_enlarged = hand * 2.5 + np.array([0.3, -0.1, 0.05])

    assert np.allclose(normalize_frame([hand]), normalize_frame([moved_and_enlarged]), atol=1e-4)


def test_the_leftmost_hand_takes_the_first_slot_whatever_the_order():
    left, right = random_hand(2, x_offset=0.0), random_hand(3, x_offset=0.5)

    assert np.array_equal(normalize_frame([left, right]), normalize_frame([right, left]))
    first, _ = slots(normalize_frame([right, left]))
    assert np.allclose(first[WRIST], 0)


def test_the_second_hand_keeps_its_place_relative_to_the_first():
    left, right = random_hand(4), random_hand(5, x_offset=0.5)
    scale = np.linalg.norm(left[MIDDLE_MCP] - left[WRIST])

    _, second = slots(normalize_frame([left, right]))

    assert np.allclose(second, (right - left[WRIST]) / scale, atol=1e-5)


def test_no_hand_gives_zeros_and_a_third_hand_is_dropped():
    assert np.all(normalize_frame([]) == 0)
    three = [random_hand(6), random_hand(7, 0.3), random_hand(8, 0.6)]
    assert normalize_frame(three).shape == (config.FRAME_FEATURE_DIM,)
    assert np.array_equal(normalize_frame(three), normalize_frame(three[:2]))


def test_a_degenerate_hand_does_not_divide_by_zero():
    features = normalize_frame([np.full((21, 3), 0.5)])
    assert np.all(np.isfinite(features))


def frames(n):
    return [np.full(config.FRAME_FEATURE_DIM, float(i), dtype=np.float32) for i in range(n)]


def test_resampling_picks_evenly_spaced_frames_from_first_to_last():
    out = resample_sequence(frames(15), target_length=10)

    assert out.shape == (10, config.FRAME_FEATURE_DIM)
    picked = out[:, 0]
    assert picked[0] == 0 and picked[-1] == 14
    assert np.all(np.diff(picked) >= 1)


def test_resampling_leaves_the_right_length_alone_and_stretches_a_short_one():
    assert np.array_equal(resample_sequence(frames(10), 10)[:, 0], np.arange(10))
    short = resample_sequence(frames(4), 10)
    assert short.shape[0] == 10
    assert short[0, 0] == 0 and short[-1, 0] == 3
    assert np.all(np.diff(short[:, 0]) >= 0)


def test_resampling_nothing_gives_none_and_the_default_length_is_the_config():
    assert resample_sequence([]) is None
    assert resample_sequence(frames(15)).shape[0] == config.SEQUENCE_LENGTH


def test_flatten_gives_one_vector_per_sequence():
    seq = np.arange(10 * 126, dtype=np.float64).reshape(10, 126)
    flat = flatten_sequence(seq)
    assert flat.shape == (config.NUM_FEATURES,) and flat.dtype == np.float32
    assert flat[126] == seq[1, 0]
