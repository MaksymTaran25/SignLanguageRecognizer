"""Cross-validation, metrics and the confusion matrix."""

import os

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

import config
from classifiers import fit_model, to_features


def cross_validate(model_name, X, y, n_folds=None, augment=None,
                   target_per_class=None, seed=None):
    """Stratified k-fold cross-validation.

    Augmentation, where a model uses it, is applied inside each fold, to its
    training part only, so every prediction is made for a real recording the
    model has not seen in any form.

    Args:
        X: (N, T, F) sequences.
        y: (N,) sign names.

    Returns:
        scores: accuracy of each fold.
        predictions: (N,) the out-of-fold prediction for every sample.
    """
    n_folds = n_folds or config.N_FOLDS
    seed = config.RANDOM_STATE if seed is None else seed
    y = np.asarray(y)
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    scores = []
    predictions = np.empty(len(y), dtype=y.dtype)
    for train_idx, test_idx in folds.split(X, y):
        model = fit_model(model_name, X[train_idx], y[train_idx], augment=augment,
                          target_per_class=target_per_class)
        predictions[test_idx] = model.predict(to_features(X[test_idx]))
        scores.append(float(np.mean(predictions[test_idx] == y[test_idx])))
    return np.array(scores), predictions


def report(y_true, y_pred, labels):
    """Per-sign precision, recall and F1 as text."""
    return classification_report(y_true, y_pred, labels=labels, zero_division=0)


def confused_pairs(y_true, y_pred, labels, top_n=5):
    """The most frequent mistakes as (true sign, predicted sign, count)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.fill_diagonal(cm, 0)
    pairs = [(labels[i], labels[j], int(cm[i, j]))
             for i in range(len(labels)) for j in range(len(labels)) if cm[i, j] > 0]
    pairs.sort(key=lambda pair: pair[2], reverse=True)
    return pairs[:top_n]


def plot_confusion_matrix(y_true, y_pred, labels, save_path=None, title=None):
    """Save the confusion matrix as an image. Rows are the true sign."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    names = [label.replace("_", " ") for label in labels]
    n = len(labels)

    fig, ax = plt.subplots(figsize=(0.62 * n + 2.4, 0.62 * n + 2.0))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                dark = cm[i, j] > 0.55 * cm.max()
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if dark else "#1f2933")

    ax.set_xticks(range(n), labels=names, rotation=45, ha="right")
    ax.set_yticks(range(n), labels=names)
    ax.set_xlabel("Predicted sign")
    ax.set_ylabel("True sign")
    ax.set_title(title or "Confusion matrix", loc="left", fontsize=12, pad=12)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()

    save_path = save_path or config.CONFUSION_MATRIX_PATH
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)
    return save_path
