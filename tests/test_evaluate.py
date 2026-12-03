import numpy as np

import evaluate
from evaluate import confused_pairs, cross_validate, plot_confusion_matrix, report
from tests.helpers import make_sequences


def test_cross_validation_predicts_every_sample_once(signs):
    X, y = make_sequences(signs, per_sign=10)

    scores, predictions = cross_validate("logreg", X, y, n_folds=5)

    assert scores.shape == (5,)
    assert set(predictions) <= set(signs)
    assert np.isclose(scores.mean(), np.mean(predictions == y))
    assert scores.mean() >= 0.9


def test_no_test_sample_reaches_training_not_even_as_an_augmented_copy(signs, monkeypatch):
    X, y = make_sequences(signs, per_sign=10)
    seen = []
    real_fit = evaluate.fit_model

    def recording_fit(name, X_train, y_train, **options):
        seen.append((X_train.copy(), options))
        return real_fit(name, X_train, y_train, **options)

    monkeypatch.setattr(evaluate, "fit_model", recording_fit)
    cross_validate("knn", X, y, n_folds=5, augment=True, target_per_class=12)

    assert len(seen) == 5
    used_for_testing = np.zeros(len(X), dtype=int)
    for X_train, options in seen:
        # What cross_validate hands over is the bare training part of the fold:
        # augmentation happens after this point, inside fit_model.
        assert options["augment"] is True
        assert len(X_train) == len(X) * 4 // 5
        in_training = np.array([np.any(np.all(X_train == sample, axis=(1, 2))) for sample in X])
        assert int(in_training.sum()) == len(X_train)
        used_for_testing += ~in_training
    assert np.all(used_for_testing == 1)


def test_cross_validation_is_repeatable(signs):
    X, y = make_sequences(signs, per_sign=10, noise=0.6)
    first = cross_validate("mlp", X, y, n_folds=5, target_per_class=12)
    second = cross_validate("mlp", X, y, n_folds=5, target_per_class=12)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_confused_pairs_lists_the_most_frequent_mistakes_first():
    labels = ["no", "drink", "yes"]
    y_true = np.array(["no", "no", "no", "drink", "yes", "yes"])
    y_pred = np.array(["drink", "drink", "no", "drink", "no", "yes"])

    assert confused_pairs(y_true, y_pred, labels) == [("no", "drink", 2), ("yes", "no", 1)]
    assert confused_pairs(y_true, y_pred, labels, top_n=1) == [("no", "drink", 2)]
    assert confused_pairs(y_true, y_true, labels) == []


def test_the_report_names_every_sign():
    labels = ["no", "drink"]
    text = report(np.array(["no", "drink"]), np.array(["no", "no"]), labels)
    assert "no" in text and "drink" in text and "precision" in text


def test_the_confusion_matrix_is_written_as_an_image(tmp_path):
    labels = ["thank_you", "no"]
    path = plot_confusion_matrix(np.array(["thank_you", "no", "no"]),
                                 np.array(["thank_you", "no", "thank_you"]),
                                 labels, save_path=str(tmp_path / "figures" / "cm.png"))
    with open(path, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"
