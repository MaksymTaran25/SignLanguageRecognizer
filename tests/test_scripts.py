"""The command-line scripts, as far as they run without a camera or network."""

import sys

import numpy as np
import pytest

import benchmark
import config
import recognizer as rec
import train
from classifiers import load_model
from dataset import load_dataset


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Send everything train.py writes into a temporary folder."""
    monkeypatch.setattr(config, "CONFUSION_MATRIX_PATH", str(tmp_path / "cm.png"))
    monkeypatch.setattr(config, "MODEL_PATH", str(tmp_path / "default.pkl"))
    return tmp_path


def run_train(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["train.py", *args])
    return train.main()


def test_train_evaluates_saves_a_model_and_the_confusion_matrix(raw_dir, sandbox, monkeypatch,
                                                                capsys, signs):
    monkeypatch.setattr(config, "VOCABULARY", signs)
    model_path = sandbox / "model.pkl"

    run_train(monkeypatch, "--data", str(raw_dir), "--output", str(model_path))

    out = capsys.readouterr().out
    assert "logistic regression" in out and "augmentation" not in out
    assert "mean accuracy" in out and "fold 5" in out
    assert "on the 48 webcam recordings" in out and "on the 2 WLASL samples" in out
    assert (sandbox / "cm.png").exists()
    saved = load_model(str(model_path))
    assert saved["model"] == "logreg"
    assert saved["labels"] == sorted(signs) and saved["n_samples"] == 50

    data = load_dataset(str(raw_dir), verbose=False)
    predicted = saved["classifier"].predict(data.X.reshape(len(data), -1))
    assert np.mean(predicted == data.y) >= 0.95


def test_train_can_skip_the_evaluation(raw_dir, sandbox, monkeypatch, capsys, signs):
    monkeypatch.setattr(config, "VOCABULARY", signs)

    run_train(monkeypatch, "--data", str(raw_dir), "--model", "knn", "--skip-eval")

    assert "cross-validation" not in capsys.readouterr().out
    assert not (sandbox / "cm.png").exists()
    assert (sandbox / "default.pkl").exists()


def test_train_says_so_when_there_are_too_few_samples_to_cross_validate(
        raw_dir, sandbox, monkeypatch, capsys, signs):
    monkeypatch.setattr(config, "VOCABULARY", signs)
    for extra in sorted((raw_dir / "no").glob("sample_*.npy"))[3:]:
        extra.unlink()

    run_train(monkeypatch, "--data", str(raw_dir), "--model", "knn")

    assert "Skipping cross-validation" in capsys.readouterr().out
    assert (sandbox / "default.pkl").exists()


def test_the_mlp_is_trained_with_augmentation_and_can_be_told_not_to(raw_dir, sandbox,
                                                                       monkeypatch, capsys, signs):
    monkeypatch.setattr(config, "VOCABULARY", signs)

    run_train(monkeypatch, "--data", str(raw_dir), "--model", "mlp", "--target-per-class", "15")
    assert "mlp 512-256-128 with augmentation" in capsys.readouterr().out
    assert load_model()["model"] == "mlp"

    run_train(monkeypatch, "--data", str(raw_dir), "--model", "mlp", "--no-augment")
    assert "with augmentation" not in capsys.readouterr().out


def test_without_samples_the_scripts_say_what_to_do_and_fail(tmp_path, sandbox, monkeypatch,
                                                             capsys):
    assert run_train(monkeypatch, "--data", str(tmp_path / "nothing")) == 1
    assert "collect_data.py" in capsys.readouterr().out
    assert not (sandbox / "default.pkl").exists()

    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--data", str(tmp_path / "nothing")])
    assert benchmark.main() == 1
    assert "collect_data.py" in capsys.readouterr().out


def test_the_benchmark_prints_a_table_of_every_row_and_protocol(raw_dir, monkeypatch, capsys,
                                                               signs):
    monkeypatch.setattr(config, "VOCABULARY", signs)
    monkeypatch.setattr(benchmark, "ROWS", [("logreg", False, "sequence"), ("knn", False, "mean")])
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--data", str(raw_dir), "--repeats", "1"])

    assert benchmark.main() == 0

    out = capsys.readouterr().out
    assert "48 webcam recordings, 2 WLASL samples, 4 signs (chance: 25.0%)" in out
    table = [line for line in out.splitlines() if line.startswith("|")]
    assert table[0] == "| Model | Features | Random folds | Later takes | Other signers |"
    assert len(table) == 4
    assert table[2].startswith("| Logistic regression | 1260-D sequence | 100.0% ± 0.0% | 100.0% |")
    assert table[3].startswith("| 1-nearest neighbour | 126-D mean pose |")
    assert table[2].rstrip(" |").endswith("/2)")


def test_later_take_folds_hold_out_blocks_of_consecutive_takes(raw_dir, signs):
    data = load_dataset(str(raw_dir), verbose=False)
    webcam = data.subset(data.source == "webcam")

    folds = benchmark.block_folds(webcam, n_folds=4)

    assert len(folds) == 4
    for k, (train_idx, test_idx) in enumerate(folds):
        assert not set(train_idx) & set(test_idx)
        assert len(train_idx) + len(test_idx) == len(webcam)
        for sign in signs:
            takes = sorted(webcam.take[test_idx][webcam.y[test_idx] == sign])
            assert takes == [3 * k, 3 * k + 1, 3 * k + 2]  # 12 takes in 4 blocks of 3


def test_the_demo_describes_every_kind_of_reading():
    pytest.importorskip("cv2")
    import demo

    def text(status, **fields):
        return demo.describe(rec.Reading(status, **fields), frames_per_sign=15)

    assert text(rec.NO_HAND) == "No hand detected"
    assert text(rec.COLLECTING, buffer_fill=4) == "Collecting frames... (4/15)"
    assert text(rec.UNSURE, sign="thank_you", confidence=0.41) == "? (thank you 41%)"
    assert text(rec.HOLDING, sign="yes", confidence=0.9, hold_progress=0.5) == \
        "hold yes... 50%  (90%)"
    assert text(rec.CONFIRMED, sign="thank_you", confidence=0.93) == "thank you (93%)"


def test_wlasl_names_and_the_yt_dlp_command():
    pytest.importorskip("cv2")
    import download_wlasl

    assert download_wlasl.gloss_of("thank_you") == "thank you"
    assert download_wlasl.gloss_of("I") == "i"
    command = download_wlasl.yt_dlp_command()
    assert command == ["yt-dlp"] or command[1:] == ["-m", "yt_dlp"]
    assert download_wlasl.FRAMES_PER_CLIP >= config.FRAMES_PER_SIGN


def test_a_file_that_is_not_a_sample_does_not_count_as_extracted(tmp_path):
    pytest.importorskip("cv2")
    import download_wlasl

    good, wrong, broken = tmp_path / "a.npy", tmp_path / "b.npy", tmp_path / "c.npy"
    np.save(good, np.zeros((config.SEQUENCE_LENGTH, config.FRAME_FEATURE_DIM)))
    np.save(wrong, np.zeros(126))
    broken.write_bytes(b"")

    assert download_wlasl.has_sample_shape(str(good))
    assert not download_wlasl.has_sample_shape(str(wrong))
    assert not download_wlasl.has_sample_shape(str(broken))


def test_the_camera_scripts_import():
    pytest.importorskip("cv2")
    import collect_data
    import ui

    assert len(ui.HAND_CONNECTIONS) == 21
    assert collect_data.COUNTDOWN_FRAMES > 0
