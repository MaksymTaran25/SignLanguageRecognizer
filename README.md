# Sign Language Recognizer

[![CI](https://github.com/MaksymTaran25/SignLanguageRecognizer/actions/workflows/ci.yml/badge.svg)](https://github.com/MaksymTaran25/SignLanguageRecognizer/actions/workflows/ci.yml)

Recognizes ASL signs in real time from a webcam and speaks them. I trained it
on 11:

`hello` · `thank_you` · `yes` · `no` · `please` · `sorry` · `help` · `want` · `eat` · `drink` · `I`

The 11 are what I recorded, not a limit: the vocabulary is a list in
`config.py`, and [adding a sign](#add-a-sign) is one line there plus your
recordings of it.

You teach it your own signing: record 25 takes of each sign (about 20 minutes
for the 11), train (a second), run the demo. No samples ship with the repo.

```
Webcam → MediaPipe Hands (up to 2 hands × 21 landmarks)
       → normalization into one shared frame of reference (126 numbers per frame)
       → the last 15 frames, resampled to 10 (1260 numbers)
       → StandardScaler → logistic regression → one of the trained signs
       → majority vote over 5 predictions → hold for 1 s → shown and spoken
```

## Quick start

```bash
pip install -r requirements.txt
python collect_data.py     # record the signs with your webcam
python train.py            # cross-validate, then save the model
python demo.py             # recognize live, q to quit
```

Needs a webcam. Developed on macOS with Python 3.9; the tests also run on
Linux with Python 3.10 and 3.12 in CI.

## Results

These numbers come from my own data, which is not in the repo: 275 webcam
recordings of myself (25 per sign, one sitting) and 50 samples extracted from
[WLASL](https://github.com/dxli94/WLASL) clips of other signers. Every number
is for the 11 signs above. `python benchmark.py` prints the same table for
whatever you have recorded.

| Model | Features | Random folds | Later takes | Other signers |
|---|---|---|---|---|
| **Logistic regression** (default) | 1260-D sequence | 97.3% ± 2.1% | 98.2% | 64.0% (32/50) |
| Logistic regression | 126-D mean pose | 97.5% ± 2.1% | 97.1% | 68.0% (34/50) |
| 1-nearest neighbour | 1260-D sequence | 97.2% ± 2.2% | 97.5% | 74.0% (37/50) |
| 1-nearest neighbour | 126-D mean pose | 98.3% ± 2.3% | 97.8% | 74.0% (37/50) |
| MLP 512-256-128 + augmentation | 1260-D sequence | 96.4% ± 3.3% | 94.2% | 68.0% (34/50) |
| MLP 512-256-128 | 1260-D sequence | 94.1% ± 3.8% | 94.2% | 48.0% (24/50) |
| MLP 512-256-128 | 126-D mean pose | 93.7% ± 4.3% | 94.9% | 62.0% (31/50) |

Chance is 9.1%. The three columns are three different questions:

- **Random folds**: the webcam recordings only, stratified 5-fold
  cross-validation repeated 5 times (mean ± standard deviation over the 25
  folds). Same person, same sitting.
- **Later takes**: the webcam recordings only, each fold holding out a block of
  5 consecutive takes of every sign, so a test sample never has both of its
  neighbours in time in the training set.
- **Other signers**: trained on all 275 webcam recordings, tested on the 50
  WLASL samples. Other people, other cameras.

What I take from it:

1. **For one signer the problem is nearly linear.** Once the landmarks are
   normalized, logistic regression reaches 97% and a single nearest neighbour
   does as well. The project started with the MLP. It has about 810,000 weights
   for 275 samples and ends up a little behind (96.4%, and 94.2% on later
   takes), so the default is now the logistic regression: as accurate, a
   143 KB model in place of a 9.8 MB one, and nothing to tune. The nearest
   neighbour is not the default because it is always 100% sure, and the demo
   needs a confidence it can hold a sign back with.
2. **The motion adds nothing on this vocabulary.** The average hand pose of a
   sample (126 numbers) identifies the sign as well as the whole sequence
   (1260). The sequence input stays because it costs nothing here, but these
   results are no evidence that the model uses movement.
3. **Consecutive takes do not inflate the score.** "Later takes" matches
   "Random folds", so the cross-validation is not just matching near-copies.
4. **It does not transfer to other people.** 64 to 74% on other signers. With
   50 clips one clip is 2 points, so this column cannot rank the models; it
   shows the size of the gap.
5. **Augmentation matters for the MLP only.** It adds 2 points for the same
   signer and far more for other signers (24 to 34 of 50). It makes no
   measurable difference to the logistic regression, which trains without it.

When WLASL samples are in `data/raw`, `python train.py` trains on both kinds
together. On all 325 samples the logistic regression then scores 93.2% in
5-fold cross-validation (97.1% on the webcam recordings, 72.0% on the WLASL
samples) and `--model mlp` 94.5% (96.7% and 82.0%). Repeated five times, the
two tie overall: the MLP reads the other signers' clips better once a few of
them are in the training set, the logistic regression the webcam recordings.

![Confusion matrix](docs/confusion_matrix.png)

*Logistic regression on all 325 samples. Every sample is predicted by a model
trained without it.*

## Limitations

- **One signer.** A model trained on your recordings is a model of your hands,
  your camera and your room on one day.
- **It has no "none of these".** Any hand pose is read as one of the trained
  signs,
  and the confidence threshold filters out little of it: of 45 WLASL clips of
  nine signs outside the vocabulary, the model read 39 as one of its 11 with
  a confidence above the demo's threshold (the MLP: 40).
- **Isolated signs only.** No sentences, no fingerspelling, and nothing that
  ASL expresses with the face or the body.
- **Hands are told apart by position.** The leftmost hand in the picture is
  "the first hand". When the hands cross, the features swap.
- **Measured on 11 signs.** The code takes any number of signs, but I have not
  measured a larger vocabulary. Since the average hand pose carries the
  decision here, expect mistakes between signs with a similar hand shape as
  the list grows.
- **Landmarks depend on the library versions.** MediaPipe and OpenCV return
  slightly different landmarks for the same video from one version to the
  next. The results above were produced with MediaPipe 0.10.33 and OpenCV
  4.13. Extracting the 50 WLASL clips again with MediaPipe 1.2 and OpenCV 5.1
  changed the answer for none of them with the logistic regression, 1 with
  the nearest neighbour and 3 with the MLP.

## Usage

### Record

```bash
python collect_data.py                        # every sign, 25 takes each
python collect_data.py --signs hello yes      # some signs
python collect_data.py --samples 40
```

SPACE starts a take: a short countdown, then 15 frames. Vary distance, angle
and speed a little between takes. `python dataset.py` shows what is on disk.

Samples go to `data/raw/{sign}/sample_0000.npy`, one `(10, 126)` array each.
The folder is ignored by git.

### Other signers (optional)

```bash
python download_wlasl.py                  # download the clips, extract samples
python download_wlasl.py --extract-only   # from the clips already on disk
```

Downloads the WLASL clips of the vocabulary's signs with yt-dlp and extracts
one sample per clip. Many of the listed clips are gone from the sites that hosted them;
I got 2 to 7 per sign. They give you the "Other signers" test. WLASL has its
own terms of use; read them first.

### Train

```bash
python train.py                  # cross-validate, save models/sign_classifier.pkl
python train.py --model mlp      # logreg (default), mlp, knn
python train.py --folds 10
python train.py --skip-eval      # fit and save only
```

Prints the accuracy per fold, precision and recall per sign and the most
frequent mistakes, and writes the confusion matrix to
`models/confusion_matrix.png`. The saved model is then fitted on all samples.
Like `data/`, the `models/` folder is ignored by git.

### Benchmark

```bash
python benchmark.py
python benchmark.py --repeats 2   # faster, noisier
```

### Demo

```bash
python demo.py
python demo.py --threshold 0.7    # ask for more confidence
python demo.py --hold-time 0.5    # recognize faster
python demo.py --no-voice
```

The window shows the landmarks, the current reading, its confidence, the frame
rate and how full the buffer is. A sign is spoken once, and again only after
another sign or after the hands have left the picture. Speech uses the `say`
program on macOS and pyttsx3 elsewhere, if it is installed.

### Add a sign

```bash
# 1. add "water" to VOCABULARY in config.py
python collect_data.py --signs water   # 2. record it
python train.py                        # 3. train again
```

Nothing else changes: the recorder, the training and the WLASL download read
that list, and the demo takes its signs from the trained model. Write a sign
of two words with an underscore, as in `thank_you`; the name is also what the
WLASL download looks up. After adding signs, look at the confusion matrix
`train.py` writes to see which ones the model mixes up.

## How it works

**Features** (`keypoints.py`). MediaPipe gives 21 landmarks per hand in image
coordinates. Both hands are moved into one frame of reference: the wrist of
the leftmost hand is the origin, and that hand's wrist to middle knuckle
distance is the unit. This removes where the hands are in the picture and how
far they are from the camera, and keeps where they are relative to each other,
which is what two-handed signs such as `help` and `want` need. A missing second
hand is 63 zeros.

**Samples.** A take is 15 frames, of which those with a detected hand are
resampled to 10. The demo keeps the last 15 such frames and resamples them the
same way, so a live window has the shape of a training sample.

**Augmentation** (`dataset.py`, used by the MLP). One scale and one rotation
for the whole sequence, small noise on every landmark, and a slight time
warp. Only training data is ever augmented: in cross-validation the copies are
made inside each fold, from its training part.

**Steady readings** (`recognizer.py`). A prediction per frame flickers, so the
demo takes a majority vote over the last 5 predictions and counts a sign only
after it has been the confident result for a full second. A frame without a
detected hand costs one buffered frame, so a short detector dropout does not
restart anything. This part has no camera or window in it and is tested with
made-up frames.

## Project structure

```
├── config.py           # vocabulary, sizes, defaults
├── keypoints.py        # MediaPipe extraction, normalization, resampling
├── dataset.py          # loading samples, augmentation
├── classifiers.py      # the three models, saving and loading
├── evaluate.py         # cross-validation, report, confusion matrix
├── train.py            # evaluate and train
├── benchmark.py        # models x features x test protocols
├── recognizer.py       # per-frame predictions → steady readings
├── demo.py             # live recognition
├── collect_data.py     # record samples with the webcam
├── download_wlasl.py   # WLASL clips → samples of other signers
├── ui.py, voice.py     # camera and drawing helpers, text-to-speech
├── tests/              # 60 tests, no camera or network needed
├── docs/               # the figure in this README
├── data/raw/           # your samples (created on first use, not committed)
└── models/             # trained model, MediaPipe model (same)
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests run on made-up samples in the shape of real ones. They cover the
normalization, the sample numbering (a new take must never overwrite an old
one), the augmentation, that no test sample can reach training in
cross-validation, that a saved model answers with sign names, and the demo's
reading logic.

## License

[MIT](LICENSE)
