"""Audio steps shared by training and live detection, so both see identical features."""
import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16000
WIN = SR       # 1 s window: a cough lasts well under a second
HOP = SR // 2
LABELS = ["cough", "speech", "noise"]
# Coughs carry energy well above speech pitch; 80 Hz removes mains hum, rumble and DC offset.
SOS = butter(4, 80, "highpass", fs=SR, output="sos")

STATS = ["rms", "zcr", "centroid", "bandwidth", "rolloff"]
FEATURE_NAMES = [f"{n}_{s}" for s in ("mean", "std") for n in [f"mfcc{i}" for i in range(20)] + STATS]


def load(file):
    """Any file libsndfile reads -> float mono at 16 kHz."""
    x, sr = sf.read(file, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype("float32")
    return x


def windows(x):
    """Overlapping 1 s windows; a shorter clip is zero-padded to one window."""
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    return np.stack([x[i:i + WIN] for i in range(0, len(x) - WIN + 1, HOP)])


def clean(w):
    """High-pass then peak-normalise one window, so loudness and mic gain do not decide the class."""
    w = sosfiltfilt(SOS, w)
    return (w / max(np.abs(w).max(), 1e-4)).astype("float32")


def features(w):
    """50 numbers for one raw window: mean and std over time of 20 MFCCs and 5 spectral measures."""
    w = clean(w)
    S = np.abs(librosa.stft(w, n_fft=512, hop_length=256))
    mel = librosa.feature.melspectrogram(S=S**2, sr=SR, n_mels=40)
    f = np.vstack([
        librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20),
        librosa.feature.rms(S=S, frame_length=512),
        librosa.feature.zero_crossing_rate(w, frame_length=512, hop_length=256),
        librosa.feature.spectral_centroid(S=S, sr=SR),
        librosa.feature.spectral_bandwidth(S=S, sr=SR),
        librosa.feature.spectral_rolloff(S=S, sr=SR),
    ])
    return np.concatenate([f.mean(axis=1), f.std(axis=1)])


def logmel(w):
    """CNN input for one raw window: 64 Mel bands over time."""
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=clean(w), sr=SR, n_fft=512, hop_length=256, n_mels=64))
    return ((m + 40) / 40).astype("float32")[..., None]
