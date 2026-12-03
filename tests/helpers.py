"""Made-up samples in the shape of the real ones, so no test needs a camera."""

import zlib

import numpy as np

import config

T = config.SEQUENCE_LENGTH
SHAPE = (T, config.MAX_HANDS, config.LANDMARKS_PER_HAND, config.COORDS_PER_LANDMARK)


def make_sequences(signs, per_sign, seed=0, two_handed=(), noise=0.05):
    """`per_sign` noisy copies of one fixed trajectory per sign.

    A trajectory is a random hand pose that drifts steadily to another one.
    Like real samples, the wrist of the first hand is at the origin and a
    missing second hand is all zeros.
    """
    rng = np.random.RandomState(seed)
    X, y = [], []
    for sign in signs:
        of_sign = np.random.RandomState(zlib.crc32(sign.encode()))
        pose, move = of_sign.normal(size=SHAPE[1:]), 0.5 * of_sign.normal(size=SHAPE[1:])
        prototype = pose + np.linspace(0, 1, T)[:, None, None, None] * move
        prototype[:, 0, 0, :] = 0
        if sign not in two_handed:
            prototype[:, 1] = 0
        for _ in range(per_sign):
            sample = prototype + rng.normal(0, noise, size=SHAPE) * (prototype != 0)
            X.append(sample.reshape(T, config.FRAME_FEATURE_DIM))
            y.append(sign)
    return np.stack(X).astype(np.float32), np.array(y)
