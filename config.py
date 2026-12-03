"""Configuration for the Sign Language Recognizer."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "sign_classifier.pkl")
CONFUSION_MATRIX_PATH = os.path.join(MODELS_DIR, "confusion_matrix.png")

# The signs the scripts record, download and train on. To add a sign, add it
# here and record samples for it.
VOCABULARY = [
    "hello", "thank_you", "yes", "no", "please",
    "sorry", "help", "want", "eat", "drink", "I",
]

# MediaPipe hand topology
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3  # x, y, z
MAX_HANDS = 2  # two-handed signs: help, want
HAND_FEATURE_DIM = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
FRAME_FEATURE_DIM = MAX_HANDS * HAND_FEATURE_DIM  # 126

# A sign is captured as FRAMES_PER_SIGN frames (recording, video extraction and
# the live buffer alike) and resampled to SEQUENCE_LENGTH evenly spaced frames
# before it reaches the model.
FRAMES_PER_SIGN = 15
SEQUENCE_LENGTH = 10
NUM_FEATURES = SEQUENCE_LENGTH * FRAME_FEATURE_DIM  # 1260

SAMPLES_PER_SIGN = 25  # recordings per sign in one run of collect_data.py

# The MLP (`--model mlp`). The default model has no settings to tune.
HIDDEN_LAYERS = (512, 256, 128)
LEARNING_RATE = 0.001
L2_ALPHA = 0.001
MAX_ITER = 1000
EARLY_STOPPING = True

# Training and evaluation
DEFAULT_MODEL = "logreg"  # see classifiers.py and the benchmark in the README
TARGET_PER_CLASS = 60  # samples per sign after augmentation, for models that use it
N_FOLDS = 5
RANDOM_STATE = 42

# Live demo
DEMO_CONFIDENCE_THRESHOLD = 0.55
DEMO_SMOOTHING_WINDOW = 5
DEMO_HOLD_SECONDS = 1.0
