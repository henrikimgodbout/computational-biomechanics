"""Synthetic head-impact acceleration traces.

The original course dataset is not public, so this module generates a
stand-in dataset with the same structure: 829 impacts, 160 samples each,
sampled at 3200 Hz (a 50 ms window).

Each trace is a half-sine acceleration pulse (a common idealised impact
shape) with a random peak, duration and onset, plus measurement noise.
These numbers are made up for demonstration. They do not describe real
athletes and should not be used to draw conclusions about head injury.
"""

from __future__ import annotations

import numpy as np

FS_HZ = 3200.0
N_SAMPLES = 160
N_IMPACTS = 829


def half_sine(t: np.ndarray, onset: float, duration: float, peak_g: float) -> np.ndarray:
    """Half-sine pulse starting at `onset` (s) lasting `duration` (s) with peak `peak_g` (g)."""
    phase = (t - onset) / duration
    pulse = peak_g * np.sin(np.pi * phase)
    pulse[(phase < 0) | (phase > 1)] = 0.0
    return pulse


def make_dataset(n_impacts: int = N_IMPACTS, n_samples: int = N_SAMPLES,
                 fs_hz: float = FS_HZ, seed: int = 7):
    """Return (time_s, accel_g) with accel_g shaped (n_samples, n_impacts)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs_hz
    peaks = rng.lognormal(mean=np.log(25.0), sigma=0.55, size=n_impacts)  # g
    durations = rng.uniform(0.008, 0.025, size=n_impacts)  # s
    onsets = rng.uniform(0.004, 0.015, size=n_impacts)  # s
    accel = np.empty((n_samples, n_impacts))
    for k in range(n_impacts):
        accel[:, k] = half_sine(t, onsets[k], durations[k], peaks[k])
    accel += rng.normal(0.0, 0.5, size=accel.shape)  # sensor noise, g
    return t, np.abs(accel)  # resultant acceleration is non-negative
