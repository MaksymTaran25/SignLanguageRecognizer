import numpy as np
import pytest

import config
import dataset
from dataset import (
    WEBCAM,
    WLASL,
    augment_dataset,
    augment_sequence,
    load_dataset,
    load_raw_dir,
    next_sample_index,
    sample_source,
)
from tests.helpers import SHAPE, make_sequences


def hands(seq):
    return seq.reshape(SHAPE)


# --- loading ---------------------------------------------------------------

def test_the_file_name_tells_where_a_sample_came_from():
    assert sample_source("sample_0007.npy") == WEBCAM
    assert sample_source("sample_7.npy") == WLASL
    assert sample_source("sample_12345.npy") == WLASL
    assert sample_source("notes.txt") is None
    assert sample_source("sample_0007.npy.bak") is None


def test_loading_a_folder_reads_every_sign_with_source_and_order(raw_dir, signs):
    data, skipped = load_raw_dir(str(raw_dir), vocabulary=signs)

    assert skipped == 0
    assert len(data) == 4 * 12 + 2
    assert data.X.shape[1:] == dataset.SAMPLE_SHAPE and data.X.dtype == np.float32
    assert data.labels == signs

    yes = data.subset(data.y == "yes")
    assert list(yes.source) == [WEBCAM] * 12 + [WLASL] * 2
    assert list(yes.take[:12]) == list(range(12))
    # WLASL samples are ordered by their number: sample_2 before sample_11.
    assert np.array_equal(yes.X[12], np.load(raw_dir / "yes" / "sample_2.npy"))
    assert np.array_equal(yes.X[13], np.load(raw_dir / "yes" / "sample_11.npy"))


def test_samples_of_another_shape_and_other_files_are_left_out(raw_dir, signs):
    np.save(raw_dir / "no" / "sample_0099.npy", np.zeros(126, dtype=np.float32))
    (raw_dir / "no" / "notes.txt").write_text("not a sample")

    data, skipped = load_raw_dir(str(raw_dir), vocabulary=signs)

    assert skipped == 1
    assert int(np.sum(data.y == "no")) == 12


def test_signs_outside_the_vocabulary_are_ignored(raw_dir):
    data, _ = load_raw_dir(str(raw_dir), vocabulary=["hello", "no"])
    assert set(data.y) == {"hello", "no"}


def test_an_empty_folder_is_an_error_that_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="collect_data.py"):
        load_dataset(str(tmp_path), verbose=False)


def test_labels_follow_the_order_of_the_vocabulary():
    X, y = make_sequences(["I", "hello", "eat"], per_sign=2)
    data = dataset.SignDataset(X, y, np.array([WEBCAM] * 6), np.arange(6))
    assert data.labels == [s for s in config.VOCABULARY if s in {"I", "hello", "eat"}]


# --- numbering of new recordings ------------------------------------------

def test_the_next_recording_never_takes_an_existing_name(tmp_path):
    assert next_sample_index(str(tmp_path)) == 0

    for name in ("sample_0002.npy", "sample_0005.npy"):
        (tmp_path / name).touch()
    # Two files with a gap before them: counting the files would give 2 and
    # overwrite sample_0002.
    assert next_sample_index(str(tmp_path)) == 6

    (tmp_path / "sample_40.npy").touch()  # a WLASL sample does not count
    assert next_sample_index(str(tmp_path)) == 6


# --- augmentation ----------------------------------------------------------

def test_an_augmented_sequence_is_a_new_sample_of_the_same_shape(sequences):
    seq = sequences[0][0]
    out = augment_sequence(seq, np.random.RandomState(0))

    assert out.shape == seq.shape and out.dtype == np.float32
    assert not np.allclose(out, seq)
    assert np.allclose(out, seq, atol=1.5)  # a variation, not a different motion
    assert np.array_equal(out, augment_sequence(seq, np.random.RandomState(0)))


def test_a_missing_hand_and_the_origin_stay_exactly_zero(sequences):
    X, y = sequences
    one_handed = X[y == "hello"][0]
    for seed in range(20):
        out = hands(augment_sequence(one_handed, np.random.RandomState(seed)))
        assert np.all(out[:, 1] == 0), "the missing second hand must stay missing"
        assert np.all(out[:, 0, 0] == 0), "the wrist of the first hand is the origin"


def test_a_hand_that_appears_midway_is_never_blended_with_nothing(sequences):
    X, y = sequences
    seq = hands(X[y == "help"][0]).copy()
    seq[:5, 1] = 0  # the second hand enters the picture at frame 5
    smallest = np.linalg.norm(seq[5:, 1].reshape(5, -1), axis=1).min()

    for seed in range(50):
        out = hands(augment_sequence(seq.reshape(sequences[0][0].shape),
                                     np.random.RandomState(seed)))
        sizes = np.linalg.norm(out[:, 1].reshape(len(out), -1), axis=1)
        present = sizes > 0
        # A blend of a frame with the hand and a frame without it would be a
        # hand of a fraction of the size.
        assert np.all(sizes[present] > 0.8 * smallest), f"shrunken hand with seed {seed}"


def test_every_sign_is_topped_up_to_the_target_and_the_originals_are_kept():
    X, y = make_sequences(["hello", "yes"], per_sign=4)
    X, y = np.concatenate([X, X[:3]]), np.concatenate([y, y[:3]])  # hello: 7, yes: 4

    X_aug, y_aug = augment_dataset(X, y, target_per_class=6)

    assert np.array_equal(X_aug[:len(X)], X) and list(y_aug[:len(y)]) == list(y)
    assert int(np.sum(y_aug == "hello")) == 7  # already above the target
    assert int(np.sum(y_aug == "yes")) == 6
    assert X_aug.shape[1:] == X.shape[1:]


def test_augmentation_is_repeatable_and_keeps_the_layout_it_was_given():
    X, y = make_sequences(["hello", "yes"], per_sign=3)
    flat = X.reshape(len(X), -1)

    a, _ = augment_dataset(flat, y, target_per_class=5)
    b, _ = augment_dataset(flat, y, target_per_class=5)
    c, _ = augment_dataset(flat, y, target_per_class=5, seed=7)

    assert a.shape == (10, config.NUM_FEATURES)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
