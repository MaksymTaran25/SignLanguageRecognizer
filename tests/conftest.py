import numpy as np
import pytest

from tests.helpers import make_sequences


@pytest.fixture
def signs():
    return ["hello", "yes", "no", "help"]


@pytest.fixture
def sequences(signs):
    return make_sequences(signs, per_sign=12, two_handed=("help",))


@pytest.fixture
def raw_dir(tmp_path, sequences):
    """A data/raw folder: webcam recordings, plus two WLASL samples of 'yes'."""
    X, y = sequences
    for sign in sorted(set(y)):
        folder = tmp_path / sign
        folder.mkdir()
        for i, sample in enumerate(X[y == sign]):
            np.save(folder / f"sample_{i:04d}.npy", sample)
    np.save(tmp_path / "yes" / "sample_11.npy", X[0])
    np.save(tmp_path / "yes" / "sample_2.npy", X[1])
    return tmp_path
