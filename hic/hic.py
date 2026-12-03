"""Head Injury Criterion (HIC) for head-acceleration time series.

HIC = max over (t1, t2) of  (t2 - t1) * [ (1 / (t2 - t1)) * integral_{t1}^{t2} a(t) dt ] ** 2.5

where a(t) is the resultant head acceleration in g, time is in seconds and
(t2 - t1) is limited to a maximum window (36 ms for HIC36, 15 ms for HIC15).

Two implementations are provided:

* ``hic_bruteforce`` - a direct double loop over every allowed (t1, t2) pair.
  Easy to read and used as the reference.
* ``hic_vectorized`` - the same calculation using a cumulative integral, so every
  window of a given length is evaluated at once for every impact. Results are
  identical to the brute-force version (see tests/test_hic.py).

Both use trapezoidal integration between samples.
"""

from __future__ import annotations

import numpy as np


def cumulative_integral(accel: np.ndarray, dt: float) -> np.ndarray:
    """Trapezoidal cumulative integral along axis 0, starting at 0.

    accel: shape (n_samples,) or (n_samples, n_impacts), in g.
    Returns an array with the same shape, in g*s.
    """
    accel = np.asarray(accel, dtype=float)
    steps = 0.5 * (accel[1:] + accel[:-1]) * dt
    zero = np.zeros((1,) + accel.shape[1:])
    return np.concatenate([zero, np.cumsum(steps, axis=0)], axis=0)


def max_window_samples(dt: float, max_window_s: float) -> int:
    """Largest number of sample intervals whose duration does not exceed max_window_s."""
    return int(np.floor(max_window_s / dt + 1e-9))


def hic_bruteforce(accel: np.ndarray, dt: float, max_window_s: float = 0.036):
    """Reference HIC for a single impact using an explicit double loop.

    Returns (hic, t1_index, t2_index).
    """
    accel = np.asarray(accel, dtype=float).ravel()
    n = accel.size
    max_k = max_window_samples(dt, max_window_s)
    best, best_i, best_j = 0.0, 0, 0
    for i in range(n - 1):
        area = 0.0
        for j in range(i + 1, min(n, i + max_k + 1)):
            area += 0.5 * (accel[j - 1] + accel[j]) * dt
            duration = (j - i) * dt
            mean_accel = area / duration
            if mean_accel <= 0:
                continue
            value = duration * mean_accel ** 2.5
            if value > best:
                best, best_i, best_j = value, i, j
    return best, best_i, best_j


def hic_vectorized(accel: np.ndarray, dt: float, max_window_s: float = 0.036):
    """HIC for one or many impacts at once.

    accel: shape (n_samples,) or (n_samples, n_impacts), in g.
    Returns (hic, t1_index, t2_index); each is a scalar for one impact or an
    array of length n_impacts.
    """
    accel = np.asarray(accel, dtype=float)
    single = accel.ndim == 1
    if single:
        accel = accel[:, None]
    n, m = accel.shape
    integral = cumulative_integral(accel, dt)
    max_k = min(max_window_samples(dt, max_window_s), n - 1)

    best = np.zeros(m)
    best_i = np.zeros(m, dtype=int)
    best_j = np.zeros(m, dtype=int)
    for k in range(1, max_k + 1):  # k = window length in sample intervals
        duration = k * dt
        mean_accel = (integral[k:] - integral[:-k]) / duration  # shape (n - k, m)
        values = duration * np.clip(mean_accel, 0.0, None) ** 2.5
        start = np.argmax(values, axis=0)
        peak = values[start, np.arange(m)]
        better = peak > best
        best[better] = peak[better]
        best_i[better] = start[better]
        best_j[better] = start[better] + k

    if single:
        return float(best[0]), int(best_i[0]), int(best_j[0])
    return best, best_i, best_j
