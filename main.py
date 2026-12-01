!git clone https://github.com/isaaac-afk/emg-gesture-classification.git
%cd /content/emg-gesture-classification
!pip -q install numpy scipy scikit-learn matplotlib


# ============================================================
# TKS BUILD: EMG HAND-GESTURE CLASSIFICATION
# Simulated muscle signals -> signal filtering -> features
# -> machine learning -> evaluation
#
# IMPORTANT: This experiment uses simulated signals, not
# real human EMG recordings and not a real prosthetic hand.
# ============================================================

# 1. INSTALL AND IMPORT LIBRARIES
%pip -q install numpy scipy scikit-learn matplotlib pandas

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import signal
from scipy.signal import welch

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# 2. DEFINE THE EXPERIMENT
FS = 1000                 # Sampling frequency: 1000 samples/second
DURATION = 1.5            # Seconds per simulated trial
N_SAMPLES = int(FS * DURATION)
N_CHANNELS = 8
TRIALS_PER_GESTURE = 60

GESTURES = [
    "Rest",
    "Fist",
    "Open hand",
    "Wrist flexion",
    "Wrist extension",
    "Pinch",
]

# Each gesture has a different pattern of activation across
# the eight simulated EMG channels.
# These are invented simulation parameters, not patient data.
ACTIVATION_PROFILES = {
    "Rest":            [0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04],
    "Fist":            [0.90, 0.75, 0.35, 0.25, 0.20, 0.30, 0.45, 0.65],
    "Open hand":       [0.25, 0.35, 0.80, 0.90, 0.65, 0.30, 0.20, 0.25],
    "Wrist flexion":   [0.70, 0.85, 0.30, 0.20, 0.25, 0.45, 0.60, 0.30],
    "Wrist extension": [0.20, 0.25, 0.70, 0.85, 0.90, 0.60, 0.25, 0.20],
    "Pinch":           [0.80, 0.30, 0.20, 0.15, 0.25, 0.75, 0.85, 0.30],
}

# 3. SIMULATE EMG-LIKE SIGNALS
def simulate_emg(gesture, rng):
    """Create eight channels of synthetic EMG-like data."""

    t = np.arange(N_SAMPLES) / FS
    profile = np.array(ACTIVATION_PROFILES[gesture])

    channels = []

    for ch in range(N_CHANNELS):
        # Random amplitude variation between trials
        amplitude = profile[ch] * rng.uniform(0.8, 1.2)

        # Random muscle-like activity, with a small amount of
        # slower modulation of the signal's amplitude
        carrier = rng.normal(0, 1, N_SAMPLES)
        modulation = 0.75 + 0.25 * np.sin(
            2 * np.pi * rng.uniform(1, 4) * t
            + rng.uniform(0, 2 * np.pi)
        )

        muscle_activity = amplitude * carrier * modulation

        # Add low-frequency drift, sensor noise and 50 Hz interference
        drift = rng.normal(0, 0.05) * np.sin(
            2 * np.pi * rng.uniform(0.2, 2) * t
        )
        sensor_noise = rng.normal(0, 0.08, N_SAMPLES)
        mains_interference = (
            0.08 * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2*np.pi))
        )

        # Small cross-talk from a neighbouring channel
        cross_talk = 0.04 * np.roll(carrier, rng.integers(1, 10))

        raw = (
            muscle_activity
            + drift
            + sensor_noise
            + mains_interference
            + cross_talk
        )

        channels.append(raw)

    return np.array(channels)


# Generate the full simulated dataset
X_raw = []
y = []

for gesture in GESTURES:
    for _ in range(TRIALS_PER_GESTURE):
        X_raw.append(simulate_emg(gesture, rng))
        y.append(gesture)

X_raw = np.array(X_raw)
y = np.array(y)

print("Dataset generated successfully.")
print("Number of trials:", len(y))
print("Channels per trial:", N_CHANNELS)
print("Samples per channel:", N_SAMPLES)
print("Gesture classes:", GESTURES)
print("Raw dataset shape:", X_raw.shape)


# 4. FILTER THE SIGNALS
def filter_emg(emg, fs=FS):
    """Apply a bandpass filter and a 50 Hz notch filter."""

    # Keep frequencies between 20 and 450 Hz
    sos = signal.butter(
        4, [20, 450], btype="bandpass", fs=fs, output="sos"
    )
    filtered = signal.sosfiltfilt(sos, emg, axis=-1)

    # Reduce 50 Hz electrical mains interference
    b, a = signal.iirnotch(50, Q=30, fs=fs)
    filtered = signal.filtfilt(b, a, filtered, axis=-1)

    return filtered


X_filtered = np.array([filter_emg(trial) for trial in X_raw])

print("Filtering complete.")
print("Filtered dataset shape:", X_filtered.shape)


# 5. VISUALISE RAW VS FILTERED EMG
example_index = 65
example_channel = 0
time = np.arange(N_SAMPLES) / FS

plt.figure(figsize=(13, 5))
plt.plot(
    time,
    X_raw[example_index, example_channel],
    label="Raw simulated signal",
    alpha=0.7,
)
plt.plot(
    time,
    X_filtered[example_index, example_channel],
    label="Filtered signal",
    linewidth=1,
)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (arbitrary units)")
plt.title(f"Raw vs filtered signal — {y[example_index]}")
plt.legend()
plt.tight_layout()
plt.show()


# 6. EXTRACT FEATURES FROM EACH CHANNEL
def extract_channel_features(x, fs=FS):
    """Return five features describing one channel."""

    # Root mean square: signal magnitude
    rms = np.sqrt(np.mean(x ** 2))

    # Mean absolute value: average absolute amplitude
    mav = np.mean(np.abs(x))

    # Waveform length: cumulative signal change
    waveform_length = np.sum(np.abs(np.diff(x)))

    # Zero crossings, ignoring very small changes near zero
    threshold = 0.02
    crossings = np.sum(
        ((x[:-1] >= threshold) & (x[1:] < -threshold))
        | ((x[:-1] <= -threshold) & (x[1:] > threshold))
    )

    # Mean frequency from the power spectrum
    frequencies, power = welch(x, fs=fs, nperseg=512)
    total_power = np.sum(power)

    if total_power > 0:
        mean_frequency = np.sum(frequencies * power) / total_power
    else:
        mean_frequency = 0.0

    return [rms, mav, waveform_length, crossings, mean_frequency]


FEATURE_NAMES = ["RMS", "MAV", "Waveform length", "Zero crossings",
                 "Mean frequency"]

def extract_trial_features(trial):
    """Extract five features from each of the eight channels."""
    features = []

    for channel in trial:
        features.extend(extract_channel_features(channel))

    return features


X_features = np.array([
    extract_trial_features(trial) for trial in X_filtered
])

print("Feature extraction complete.")
print("Feature matrix shape:", X_features.shape)
print(
    f"Each trial has {N_CHANNELS} channels x "
    f"{len(FEATURE_NAMES)} features = {X_features.shape[1]} features."
)


# 7. VISUALISE THE FEATURES
plt.figure(figsize=(12, 5))
plt.imshow(X_features[:30], aspect="auto", interpolation="nearest")
plt.xlabel("Extracted feature index")
plt.ylabel("Example trial")
plt.title("Feature matrix for the first 30 trials")
plt.colorbar(label="Feature value")
plt.tight_layout()
plt.show()


# 8. SPLIT INTO TRAINING AND TEST DATA
X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.25,
    random_state=RANDOM_SEED,
    stratify=y,
)

print("Training trials:", len(y_train))
print("Testing trials:", len(y_test))


# 9. TRAIN TWO MACHINE-LEARNING MODELS
models = {
    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=2.0, gamma="scale"),
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        class_weight="balanced",
    ),
}

results = {}
predictions = {}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    predictions[model_name] = predicted
    results[model_name] = accuracy_score(y_test, predicted)

print("\nTEST SET RESULTS")
for model_name, accuracy in results.items():
    print(f"{model_name}: {accuracy:.3f} ({accuracy * 100:.1f}%)")


# 10. COMPARE THE MODELS
plt.figure(figsize=(7, 4))
plt.bar(results.keys(), [value * 100 for value in results.values()])
plt.ylabel("Test accuracy (%)")
plt.title("Model comparison on simulated EMG signals")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()


# 11. CONFUSION MATRIX FOR THE BEST TEST-SET MODEL
best_model_name = max(results, key=results.get)
best_predictions = predictions[best_model_name]

print("Best model on this test split:", best_model_name)
print("\nClassification report:")
print(classification_report(
    y_test,
    best_predictions,
    labels=GESTURES,
    zero_division=0,
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    labels=GESTURES,
    xticks_rotation=45,
    cmap="Blues",
)
plt.title(f"Confusion matrix — {best_model_name}")
plt.tight_layout()
plt.show()


# 12. FIVE-FOLD CROSS-VALIDATION
# This gives another estimate of performance across different splits.
print("\nFIVE-FOLD CROSS-VALIDATION")

for model_name, model in models.items():
    scores = cross_val_score(
        model,
        X_features,
        y,
        cv=5,
        scoring="accuracy",
    )
    print(
        f"{model_name}: "
        f"{scores.mean() * 100:.1f}% mean accuracy "
        f"(standard deviation {scores.std() * 100:.1f} percentage points)"
    )


# 13. RANDOM FOREST FEATURE IMPORTANCE
forest = models["Random Forest"]
importances = forest.feature_importances_

feature_labels = [
    f"Ch{channel + 1} - {feature}"
    for channel in range(N_CHANNELS)
    for feature in FEATURE_NAMES
]

importance_table = pd.DataFrame({
    "Feature": feature_labels,
    "Importance": importances,
}).sort_values("Importance", ascending=False)

print("\nTOP 10 FEATURES")
display(importance_table.head(10))

top_features = importance_table.head(10).sort_values("Importance")

plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Random Forest feature importance")
plt.title("Which features mattered most to the model?")
plt.tight_layout()
plt.show()


# 14. SAVE THE RESULTS
results_table = pd.DataFrame({
    "Model": list(results.keys()),
    "Test accuracy": list(results.values()),
})

results_table.to_csv("emg_model_results.csv", index=False)
importance_table.to_csv("emg_feature_importance.csv", index=False)

print("\nExperiment complete.")
print("Saved files:")
print("- emg_model_results.csv")
print("- emg_feature_importance.csv")
print("\nRemember: these results come from simulated data.")

