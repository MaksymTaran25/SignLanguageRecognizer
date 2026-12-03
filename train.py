"""Evaluate and train the sign classifier.

    python train.py                    # cross-validate, then fit and save the model
    python train.py --model mlp        # another classifier: logreg (default), mlp, knn
    python train.py --folds 10
    python train.py --augment          # add augmented copies (default for the mlp only)
    python train.py --data my_samples  # another folder of per-sign folders
    python train.py --skip-eval        # fit and save only

The numbers printed come from cross-validation: every sample is predicted by a
model that was trained without it. The model that is saved is then fitted on
all samples.
"""

import argparse

import numpy as np

import config
from classifiers import MODELS, fit_model, save_model
from dataset import WEBCAM, WLASL, load_dataset
from evaluate import confused_pairs, cross_validate, plot_confusion_matrix, report


def evaluate(dataset, model_name, n_folds, augment, target_per_class):
    """Cross-validate, print the results and save the confusion matrix."""
    labels = dataset.labels
    _, counts = np.unique(dataset.y, return_counts=True)
    if counts.min() < n_folds:
        print(f"Skipping cross-validation: it needs at least {n_folds} samples of "
              f"every sign, and the rarest sign has {counts.min()}.")
        return None

    print(f"\n{n_folds}-fold cross-validation: {MODELS[model_name].title.lower()}"
          f"{' with augmentation' if augment else ''}")
    scores, predictions = cross_validate(model_name, dataset.X, dataset.y, n_folds=n_folds,
                                         augment=augment, target_per_class=target_per_class)
    for fold, score in enumerate(scores, start=1):
        print(f"  fold {fold}: {score:.3f}")
    print(f"  mean accuracy: {scores.mean():.3f}  (standard deviation {scores.std():.3f})")
    for source, title in ((WEBCAM, "webcam recordings"), (WLASL, "WLASL samples")):
        of_source = dataset.source == source
        if of_source.any() and not of_source.all():
            correct = np.mean(predictions[of_source] == dataset.y[of_source])
            print(f"  on the {int(of_source.sum())} {title}: {correct:.3f}")

    print("\n" + report(dataset.y, predictions, labels))
    pairs = confused_pairs(dataset.y, predictions, labels)
    if pairs:
        print("Most frequent mistakes:")
        for true_sign, predicted, count in pairs:
            print(f"  {true_sign} read as {predicted}: {count}")

    path = plot_confusion_matrix(
        dataset.y, predictions, labels,
        title=f"{MODELS[model_name].title}: {len(dataset)} samples, each predicted by a "
              f"model trained without it ({n_folds}-fold)")
    print(f"\nConfusion matrix saved to {path}")
    return scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate and train the sign classifier")
    parser.add_argument("--model", choices=sorted(MODELS), default=config.DEFAULT_MODEL,
                        help=f"Classifier to train (default: {config.DEFAULT_MODEL})")
    parser.add_argument("--data", default=None,
                        help=f"Folder of per-sign folders (default: {config.RAW_DIR})")
    parser.add_argument("--folds", type=int, default=config.N_FOLDS,
                        help=f"Number of cross-validation folds (default: {config.N_FOLDS})")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None,
                        help="Add augmented copies of the training samples "
                             "(default: only for the mlp)")
    parser.add_argument("--target-per-class", type=int, default=config.TARGET_PER_CLASS,
                        help="Samples per sign after augmentation "
                             f"(default: {config.TARGET_PER_CLASS})")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Do not cross-validate, only fit and save the model")
    parser.add_argument("--output", default=None,
                        help=f"Where to save the model (default: {config.MODEL_PATH})")
    args = parser.parse_args()

    try:
        dataset = load_dataset(args.data)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    augment = MODELS[args.model].augment if args.augment is None else args.augment

    if not args.skip_eval:
        evaluate(dataset, args.model, args.folds, augment, args.target_per_class)

    print(f"\nFitting the {MODELS[args.model].title.lower()} on all {len(dataset)} samples ...")
    classifier = fit_model(args.model, dataset.X, dataset.y, augment=augment,
                           target_per_class=args.target_per_class)
    path = save_model(classifier, len(dataset), args.output)
    print(f"Model saved to {path}")
    print("Next: python demo.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
