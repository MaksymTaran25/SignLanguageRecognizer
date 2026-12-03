"""Compare the classifiers and the features under three test protocols.

    python benchmark.py               # prints the table of the README
    python benchmark.py --repeats 2   # faster, noisier

The three protocols answer different questions:

  random folds   Webcam recordings only, stratified 5-fold cross-validation,
                 repeated. How well does a model fill in recordings from the
                 same person and the same session?
  later takes    Webcam recordings only. Every fold holds out a block of
                 consecutive takes of each sign, so a test sample never has
                 its two neighbours in time in the training set.
  other signers  Trained on all webcam recordings, tested on the WLASL
                 samples: other people, other cameras.
"""

import argparse

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

import config
from classifiers import MODELS, fit_model, to_features
from dataset import WEBCAM, WLASL, load_dataset


def mean_pose(X):
    """The average frame of each sequence: the hand shape without its motion."""
    return X.mean(axis=1)


FEATURES = {
    "sequence": (None, f"{config.NUM_FEATURES}-D sequence"),
    "mean": (mean_pose, f"{config.FRAME_FEATURE_DIM}-D mean pose"),
}

# (model, augmentation, features)
ROWS = [
    ("logreg", False, "sequence"),
    ("logreg", False, "mean"),
    ("knn", False, "sequence"),
    ("knn", False, "mean"),
    ("mlp", True, "sequence"),
    ("mlp", False, "sequence"),
    ("mlp", False, "mean"),
]


def accuracy(model_name, augment, features, X_train, y_train, X_test, y_test):
    model = fit_model(model_name, X_train, y_train, augment=augment, features=features)
    return float(np.mean(model.predict(to_features(X_test, features)) == y_test))


def random_folds(webcam, n_folds, repeats):
    splitter = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=repeats,
                                       random_state=config.RANDOM_STATE)
    return list(splitter.split(webcam.X, webcam.y))


def block_folds(webcam, n_folds):
    """Folds of consecutive takes: fold k holds the k-th fifth of every sign."""
    block = np.zeros(len(webcam), dtype=int)
    for sign in webcam.labels:
        of_sign = webcam.y == sign
        block[of_sign] = webcam.take[of_sign] * n_folds // (webcam.take[of_sign].max() + 1)
    return [(np.where(block != k)[0], np.where(block == k)[0]) for k in range(n_folds)]


def run(dataset, n_folds, repeats):
    """Return one dict per row of ROWS."""
    webcam = dataset.subset(dataset.source == WEBCAM)
    others = dataset.subset(dataset.source == WLASL)
    protocols = {
        "random": random_folds(webcam, n_folds, repeats),
        "blocks": block_folds(webcam, n_folds),
    }

    results = []
    for model_name, augment, feature_key in ROWS:
        features = FEATURES[feature_key][0]
        row = {
            "model": MODELS[model_name].title + (" + augmentation" if augment else ""),
            "features": FEATURES[feature_key][1],
        }
        for protocol, splits in protocols.items():
            row[protocol] = np.array([
                accuracy(model_name, augment, features,
                         webcam.X[train], webcam.y[train], webcam.X[test], webcam.y[test])
                for train, test in splits
            ])
        row["others"] = (accuracy(model_name, augment, features,
                                  webcam.X, webcam.y, others.X, others.y)
                         if len(others) else None)
        results.append(row)
        print(f"  done: {row['model']}, {row['features']}", flush=True)
    return results, len(webcam), len(others)


def as_markdown(results, n_others):
    lines = [
        "| Model | Features | Random folds | Later takes | Other signers |",
        "|---|---|---|---|---|",
    ]
    for row in results:
        other = "n/a" if row["others"] is None else (
            f"{row['others']:.1%} ({round(row['others'] * n_others)}/{n_others})")
        lines.append(f"| {row['model']} | {row['features']} "
                     f"| {row['random'].mean():.1%} ± {row['random'].std():.1%} "
                     f"| {row['blocks'].mean():.1%} | {other} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare classifiers and features")
    parser.add_argument("--data", default=None,
                        help=f"Folder of per-sign folders (default: {config.RAW_DIR})")
    parser.add_argument("--folds", type=int, default=config.N_FOLDS)
    parser.add_argument("--repeats", type=int, default=5,
                        help="Repetitions of the random folds (default: 5)")
    args = parser.parse_args()

    try:
        dataset = load_dataset(args.data)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    _, counts = np.unique(dataset.y[dataset.source == WEBCAM], return_counts=True)
    if len(counts) < 2 or counts.min() < args.folds:
        print(f"Error: the benchmark needs at least {args.folds} webcam recordings of "
              "two or more signs. Record some with `python collect_data.py`.")
        return 1
    results, n_webcam, n_others = run(dataset, args.folds, args.repeats)

    print(f"\n{n_webcam} webcam recordings, {n_others} WLASL samples, "
          f"{len(dataset.labels)} signs (chance: {1 / len(dataset.labels):.1%})")
    print(f"Random folds: mean ± standard deviation over {args.repeats} x {args.folds} folds\n")
    print(as_markdown(results, n_others))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
