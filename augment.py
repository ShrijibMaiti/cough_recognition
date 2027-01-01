"""Training-time imitation of a cheap microphone in a room."""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from audio import SR


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


def add_noise(w, noise, snr_db):
    return w + noise * rms(w) / rms(noise) * 10 ** (-snr_db / 20)


def echo(x, rng):
    """Direct sound plus a decaying noise tail: 0.1-0.6 s reverberation, 0-15 dB below the direct sound."""
    n = int(rng.uniform(0.1, 0.6) * SR)
    tail = rng.normal(size=n) * np.exp(-6.9 * np.arange(n) / n)
    tail *= 10 ** (-rng.uniform(0, 15) / 20) / np.sqrt((tail ** 2).sum())
    return fftconvolve(x, np.concatenate([[1.0], np.zeros(rng.integers(30, 160)), tail]))[:len(x)]


def mic(x, rng):
    """Uneven frequency response, hiss, and a random recording level with clipping and 16-bit rounding."""
    x = sosfilt(butter(1, rng.uniform(20, 250), "highpass", fs=SR, output="sos"), x)
    x = sosfilt(butter(1, rng.uniform(3000, 7900), fs=SR, output="sos"), x)
    x = add_noise(x, rng.normal(size=len(x)), rng.uniform(12, 45))
    x = x / rms(x) * 10 ** (rng.uniform(-50, -12) / 20)
    return np.clip(np.round(x * 32768), -32768, 32767) / 32768
