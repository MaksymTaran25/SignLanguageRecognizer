"""Loading and augmenting the recorded hand-keypoint sequences.

A sample is a (SEQUENCE_LENGTH, FRAME_FEATURE_DIM) array in
`data/raw/{sign}/sample_*.npy`.

    python dataset.py                 # what is on disk, per sign and source

Where a sample came from is read off its file name: `collect_data.py` numbers
its recordings with four digits (`sample_0007.npy`), `download_wlasl.py` uses
the WLASL instance id as it is (`sample_7.npy`).
"""

import argparse
import os
import re
from dataclasses import dataclass

import numpy as np

import config

WEBCAM = "webcam"
WLASL = "wlasl"
SAMPLE_SHAPE = (config.SEQUENCE_LENGTH, config.FRAME_FEATURE_DIM)

_WEBCAM_NAME = re.compile(r"sample_(\d{4})\.npy")
_ANY_NAME = re.compile(r"sample_(\d+)\.npy")


@dataclass
class SignDataset:
    """Samples with their sign, their source, and their place in recording order."""

    X: np.ndarray       # (N, T, F) float32
    y: np.ndarray       # (N,) sign names
    source: np.ndarray  # (N,) WEBCAM or WLASL
    take: np.ndarray    # (N,) index among the samples of one sign and source

    def __len__(self):
        return len(self.X)

    @property
    def labels(self):
        """The signs that have samples, in vocabulary order."""
        present = set(self.y.tolist())
        known = [s for s in config.VOCABULARY if s in present]
        return known + sorted(present - set(known))

    def subset(self, mask):
        return SignDataset(self.X[mask], self.y[mask], self.source[mask], self.take[mask])


def sample_source(filename):
    """WEBCAM or WLASL for a sample file name, None for any other file."""
    if _WEBCAM_NAME.fullmatch(filename):
        return WEBCAM
    if _ANY_NAME.fullmatch(filename):
        return WLASL
    return None


def next_sample_index(sign_dir):
    """The number for the next webcam recording in `sign_dir`.

    One past the highest number in use, so a recording never takes the name of
    an existing one, also after earlier takes were deleted.
    """
    used = [int(m.group(1)) for m in map(_WEBCAM_NAME.fullmatch, os.listdir(sign_dir)) if m]
    return max(used) + 1 if used else 0


def count_samples(data_dir=None):
    """{sign: number of sample files} for every vocabulary sign."""
    data_dir = data_dir or config.RAW_DIR
    counts = {}
    for sign in config.VOCABULARY:
        sign_dir = os.path.join(data_dir, sign)
        names = os.listdir(sign_dir) if os.path.isdir(sign_dir) else []
        counts[sign] = sum(1 for name in names if sample_source(name))
    return counts


def load_raw_dir(data_dir, vocabulary=None):
    """Load `data_dir/{sign}/sample_*.npy` for every sign of the vocabulary.

    Returns the dataset and the number of files skipped for having another shape.
    """
    vocabulary = vocabulary or config.VOCABULARY
    X, y, source, take = [], [], [], []
    skipped = 0

    for sign in vocabulary:
        sign_dir = os.path.join(data_dir, sign)
        if not os.path.isdir(sign_dir):
            continue
        found = []
        for name in os.listdir(sign_dir):
            src = sample_source(name)
            if src:
                found.append((src, int(_ANY_NAME.fullmatch(name).group(1)), name))
        position = {WEBCAM: 0, WLASL: 0}
        for src, _, name in sorted(found):
            arr = np.load(os.path.join(sign_dir, name))
            if arr.shape != SAMPLE_SHAPE:
                skipped += 1
                continue
            X.append(arr.astype(np.float32))
            y.append(sign)
            source.append(src)
            take.append(position[src])
            position[src] += 1

    if not X:
        return _empty(), skipped
    return SignDataset(np.stack(X), np.array(y), np.array(source),
                       np.array(take, dtype=np.int32)), skipped


def _empty():
    return SignDataset(np.zeros((0, *SAMPLE_SHAPE), dtype=np.float32),
                       np.array([], dtype=str), np.array([], dtype=str),
                       np.array([], dtype=np.int32))


def load_dataset(data_dir=None, verbose=True):
    """Load the samples to train on, by default from data/raw."""
    data_dir = data_dir or config.RAW_DIR
    dataset, skipped = load_raw_dir(data_dir) if os.path.isdir(data_dir) else (_empty(), 0)
    if skipped and verbose:
        print(f"Skipped {skipped} sample(s) whose shape is not {SAMPLE_SHAPE}.")

    if len(dataset) == 0:
        raise ValueError(
            f"No samples found in {data_dir}.\n"
            "Record some with `python collect_data.py`, or extract WLASL clips "
            "with `python download_wlasl.py`."
        )
    if verbose:
        n_webcam = int(np.sum(dataset.source == WEBCAM))
        print(f"Loaded {len(dataset)} samples of {len(dataset.labels)} signs from {data_dir} "
              f"({n_webcam} webcam, {len(dataset) - n_webcam} WLASL)")
    return dataset


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def _jitter_time(pts, rng, amount):
    """Shift every frame by up to `amount` of the sequence length, interpolating.

    A hand that is missing in one of the two frames to blend is not interpolated
    with zeros, which would draw a shrunken hand near the origin: the nearer
    frame is taken as it is.
    """
    T = pts.shape[0]
    idx = np.clip(np.arange(T) + rng.uniform(-amount, amount, size=T) * (T - 1), 0, T - 1)
    lo = np.floor(idx).astype(int)
    hi = np.clip(lo + 1, 0, T - 1)
    frac = (idx - lo).astype(np.float32)

    present = np.any(np.abs(pts) > 1e-6, axis=(2, 3))            # (T, hands)
    blend = present[lo] & present[hi]
    weight = np.where(blend, frac[:, None], np.round(frac)[:, None])[:, :, None, None]
    return pts[lo] * (1 - weight) + pts[hi] * weight


def augment_sequence(seq, rng, noise_std=0.015, scale_range=(0.92, 1.08),
                     rot_range_rad=0.18, time_jitter=0.10):
    """A plausible variation of one recorded sequence.

    One scale and one in-plane rotation are applied to the whole sequence, so
    the motion stays the same sign. Small independent noise on every landmark
    stands in for detector jitter, and the time jitter for a slightly different
    signing speed.

    Args:
        seq: (T, F) array.
        rng: np.random.RandomState.
    """
    T, F = seq.shape
    pts = seq.reshape(T, config.MAX_HANDS, config.LANDMARKS_PER_HAND,
                      config.COORDS_PER_LANDMARK).astype(np.float32)

    if time_jitter > 0 and T > 2:
        pts = _jitter_time(pts, rng, time_jitter)

    pts = pts * rng.uniform(*scale_range)

    angle = rng.uniform(-rot_range_rad, rot_range_rad)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    pts[..., :2] = pts[..., :2] @ rotation.T

    # Landmarks at exactly zero are a missing hand or the origin (the wrist of
    # the first hand). Both are zero in every real sample and stay that way.
    nonzero = np.any(np.abs(pts) > 1e-6, axis=-1, keepdims=True)
    pts = pts + rng.normal(0, noise_std, size=pts.shape).astype(np.float32) * nonzero

    return pts.reshape(T, F).astype(np.float32)


def augment_dataset(X, y, target_per_class=None, seed=None):
    """Top every sign up to `target_per_class` samples with augmented copies.

    Only ever call this on training data: a copy of a test sample in the
    training set would make the test meaningless.

    Args:
        X: (N, T, F) or (N, T*F) array.
        y: (N,) labels.

    Returns:
        X and y with the copies appended, X in the shape it came in.
    """
    target_per_class = target_per_class or config.TARGET_PER_CLASS
    rng = np.random.RandomState(config.RANDOM_STATE if seed is None else seed)
    y = np.asarray(y)
    flat_input = X.ndim == 2
    X3 = X.reshape(-1, *SAMPLE_SHAPE) if flat_input else X

    new_X, new_y = [], []
    classes, counts = np.unique(y, return_counts=True)
    for cls, count in zip(classes, counts):
        cls_X = X3[y == cls]
        for _ in range(max(0, target_per_class - count)):
            new_X.append(augment_sequence(cls_X[rng.randint(len(cls_X))], rng))
            new_y.append(cls)

    if new_X:
        X3 = np.concatenate([X3, np.stack(new_X)]).astype(np.float32)
        y = np.concatenate([y, np.array(new_y, dtype=y.dtype)])
    return (X3.reshape(len(X3), -1) if flat_input else X3), y


def main():
    parser = argparse.ArgumentParser(description="Show what samples are on disk")
    parser.add_argument("--data", default=None,
                        help=f"Folder of per-sign folders (default: {config.RAW_DIR})")
    args = parser.parse_args()

    try:
        dataset = load_dataset(args.data)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    print(f"\n  {'sign':12s} {'webcam':>6s} {'WLASL':>6s}")
    for sign in dataset.labels:
        of_sign = dataset.source[dataset.y == sign]
        n_webcam = int(np.sum(of_sign == WEBCAM))
        print(f"  {sign:12s} {n_webcam:6d} {len(of_sign) - n_webcam:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
