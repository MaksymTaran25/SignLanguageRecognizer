import pickle

import numpy as np
import pytest

import classifiers
import config
from classifiers import MODELS, SignClassifier, fit_model, load_model, save_model, to_features
from tests.helpers import make_sequences


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_learns_separable_signs_and_answers_with_names(name, signs):
    X, y = make_sequences(signs, per_sign=12, seed=0)
    X_new, y_new = make_sequences(signs, per_sign=5, seed=1)

    model = fit_model(name, X, y, augment=False)
    predicted = model.predict(to_features(X_new))
    probabilities = model.predict_proba(to_features(X_new))

    assert set(predicted) <= set(signs)
    assert np.mean(predicted == y_new) >= 0.9
    assert list(model.classes_) == sorted(signs)
    assert probabilities.shape == (len(X_new), len(signs))
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_probability_columns_belong_to_the_signs_of_classes():
    # Trained on three signs that are not the first three of the vocabulary:
    # reading column k as VOCABULARY[k] would name the wrong sign.
    signs = ["yes", "drink", "I"]
    assert [config.VOCABULARY.index(s) for s in signs] != [0, 1, 2]
    X, y = make_sequences(signs, per_sign=10)

    model = fit_model("logreg", X, y, augment=False)
    probabilities = model.predict_proba(to_features(X))

    named = model.classes_[np.argmax(probabilities, axis=1)]
    assert np.mean(named == y) >= 0.95
    assert np.array_equal(named, model.predict(to_features(X)))


def test_augmented_training_still_predicts_the_real_signs(signs):
    X, y = make_sequences(signs, per_sign=6, two_handed=("help",))
    model = fit_model("mlp", X, y, augment=True, target_per_class=15)
    assert np.mean(model.predict(to_features(X)) == y) >= 0.9


def test_only_the_mlp_is_augmented_unless_asked(signs, monkeypatch):
    X, y = make_sequences(signs, per_sign=6)
    calls = []

    def counting(X, y, target_per_class=None):
        calls.append(target_per_class)
        return X, y

    monkeypatch.setattr(classifiers, "augment_dataset", counting)
    assert config.DEFAULT_MODEL == "logreg"
    for name, augment, expected in [("logreg", None, 0), ("knn", None, 0), ("mlp", None, 1),
                                    ("logreg", True, 1), ("mlp", False, 0), (None, None, 0)]:
        calls.clear()
        fit_model(name, X, y, augment=augment, target_per_class=9)
        assert len(calls) == expected, (name, augment)


def test_custom_features_are_used_for_training(signs):
    X, y = make_sequences(signs, per_sign=8)

    def mean_pose(sequences):
        return sequences.mean(axis=1)

    model = fit_model("knn", X, y, augment=False, features=mean_pose)
    assert model.pipeline.named_steps["scaler"].n_features_in_ == config.FRAME_FEATURE_DIM
    assert np.mean(model.predict(mean_pose(X)) == y) == 1.0


def test_an_unknown_model_name_is_refused():
    with pytest.raises(ValueError, match="Unknown model"):
        SignClassifier("transformer")


def test_a_saved_model_comes_back_with_its_labels(tmp_path, signs):
    X, y = make_sequences(signs, per_sign=8)
    model = fit_model("logreg", X, y, augment=False)

    path = save_model(model, n_samples=len(X), path=str(tmp_path / "m" / "model.pkl"))
    saved = load_model(path)

    assert saved["model"] == "logreg" and saved["n_samples"] == len(X)
    assert saved["labels"] == sorted(signs)
    assert np.array_equal(saved["classifier"].predict(to_features(X)),
                          model.predict(to_features(X)))


def test_loading_explains_a_missing_an_old_and_a_mismatched_model(tmp_path, signs, monkeypatch):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_model(str(tmp_path / "nothing.pkl"))

    old = tmp_path / "old.pkl"
    old.write_bytes(pickle.dumps(["a bare object, as older versions saved it"]))
    with pytest.raises(ValueError, match="older version"):
        load_model(str(old))

    X, y = make_sequences(signs, per_sign=6)
    path = save_model(fit_model("knn", X, y, augment=False), len(X), str(tmp_path / "m.pkl"))
    monkeypatch.setattr(config, "SEQUENCE_LENGTH", config.SEQUENCE_LENGTH + 2)
    with pytest.raises(ValueError, match="config.py"):
        load_model(path)
