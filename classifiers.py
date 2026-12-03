"""The classifiers: logistic regression (the default), an MLP and 1-nearest neighbour.

Each one takes flattened sequences (N, SEQUENCE_LENGTH * FRAME_FEATURE_DIM)
and predicts sign names.
"""

import os
import pickle
from typing import Callable, NamedTuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from dataset import augment_dataset


def _mlp(verbose):
    return MLPClassifier(
        hidden_layer_sizes=config.HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=config.L2_ALPHA,
        learning_rate_init=config.LEARNING_RATE,
        max_iter=config.MAX_ITER,
        early_stopping=config.EARLY_STOPPING,
        validation_fraction=0.15,
        random_state=config.RANDOM_STATE,
        verbose=verbose,
    )


def _logreg(verbose):
    return LogisticRegression(max_iter=3000, random_state=config.RANDOM_STATE)


def _knn(verbose):
    return KNeighborsClassifier(n_neighbors=1)


class Model(NamedTuple):
    title: str
    build: Callable
    augment: bool  # whether training adds augmented copies by default


# Augmentation helps the MLP, which has far more weights than there are
# samples. It makes no measurable difference to the other two.
MODELS = {
    "logreg": Model("Logistic regression", _logreg, augment=False),
    "mlp": Model("MLP 512-256-128", _mlp, augment=True),
    "knn": Model("1-nearest neighbour", _knn, augment=False),
}


class SignClassifier:
    """StandardScaler + classifier, trained on and predicting sign names.

    Inside, the signs are numbered 0..K-1 in the order of `classes_`, which is
    also the order of the columns of `predict_proba`. scikit-learn's MLP with
    early stopping does not take text labels in every version, and the fixed
    numbering leaves no room for a column to be read as the wrong sign.
    """

    def __init__(self, name=None, verbose=False):
        self.name = name or config.DEFAULT_MODEL
        if self.name not in MODELS:
            raise ValueError(f"Unknown model '{self.name}'. Choose from: {', '.join(MODELS)}")
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", MODELS[self.name].build(verbose)),
        ])
        self.classes_ = None

    def fit(self, features, y):
        self.classes_, codes = np.unique(np.asarray(y).astype(str), return_inverse=True)
        self.pipeline.fit(features, codes)
        return self

    def predict(self, features):
        return self.classes_[self.pipeline.predict(features)]

    def predict_proba(self, features):
        return self.pipeline.predict_proba(features)


def fit_model(name, X, y, augment=None, target_per_class=None, features=None,
              verbose=False):
    """Fit a model on training sequences.

    Args:
        X: (N, T, F) training sequences.
        y: (N,) sign names.
        augment: add augmented copies of the sequences before fitting. They
            are made here and nowhere else, so they can never reach a test
            set. Defaults to what suits the model.
        features: optional function from (N, T, F) sequences to (N, D)
            features, used in place of plain flattening.
    """
    name = name or config.DEFAULT_MODEL
    if MODELS[name].augment if augment is None else augment:
        X, y = augment_dataset(X, y, target_per_class=target_per_class)
    return SignClassifier(name, verbose=verbose).fit(to_features(X, features), y)


def to_features(X, features=None):
    return features(X) if features else X.reshape(len(X), -1)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------

def save_model(classifier, n_samples, path=None):
    """Save a fitted classifier together with what is needed to use it safely."""
    path = path or config.MODEL_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    saved = {
        "classifier": classifier,
        "model": classifier.name,
        "labels": [str(label) for label in classifier.classes_],
        "sequence_length": config.SEQUENCE_LENGTH,
        "frame_feature_dim": config.FRAME_FEATURE_DIM,
        "n_samples": int(n_samples),
    }
    with open(path, "wb") as f:
        pickle.dump(saved, f)
    return path


def load_model(path=None):
    """Load a model saved by `save_model`.

    Returns the saved dict. Its "classifier" is a fitted SignClassifier.

    Only load files you trained yourself: unpickling runs code from the file.
    """
    path = path or config.MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model at {path}. Run `python train.py` first.")
    with open(path, "rb") as f:
        saved = pickle.load(f)

    if not isinstance(saved, dict) or "classifier" not in saved:
        raise ValueError(f"{path} was saved by an older version of this project. "
                         "Run `python train.py` to train it again.")
    expected = (config.SEQUENCE_LENGTH, config.FRAME_FEATURE_DIM)
    found = (saved["sequence_length"], saved["frame_feature_dim"])
    if found != expected:
        raise ValueError(f"{path} was trained on sequences of shape {found}, but "
                         f"config.py now says {expected}. Run `python train.py` again.")
    return saved
