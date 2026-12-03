import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hic"))

from hic import hic_bruteforce, hic_vectorized  # noqa: E402
from synthetic import half_sine, make_dataset  # noqa: E402

DT = 1.0 / 3200.0


def square_pulse(amplitude_g, n_on, n_before=20, n_after=20):
    return np.r_[np.zeros(n_before), np.full(n_on, amplitude_g), np.zeros(n_after)]


@pytest.mark.parametrize("n_on", [20, 40, 80])
def test_square_pulse_matches_closed_form(n_on):
    # For a square pulse of amplitude A lasting T <= 36 ms, HIC = T * A**2.5.
    amplitude = 60.0
    accel = square_pulse(amplitude, n_on)
    expected = ((n_on - 1) * DT) * amplitude ** 2.5  # flat top spans n_on - 1 intervals
    hic, _, _ = hic_vectorized(accel, DT)
    assert hic == pytest.approx(expected, rel=1e-9)


def test_window_is_capped_at_36_ms():
    # A long constant pulse: the best window is exactly the 36 ms cap.
    amplitude = 50.0
    accel = np.full(400, amplitude)
    hic, i1, i2 = hic_vectorized(accel, DT)
    assert (i2 - i1) * DT <= 0.036 + 1e-12
    assert hic == pytest.approx(115 * DT * amplitude ** 2.5, rel=1e-9)


def test_half_sine_converges_with_sampling_rate():
    # The 3200 Hz result should be close to a finely sampled reference.
    peak, duration = 80.0, 0.012
    coarse_t = np.arange(160) * DT
    fine_dt = DT / 20
    fine_t = np.arange(160 * 20) * fine_dt
    coarse = hic_vectorized(half_sine(coarse_t, 0.005, duration, peak), DT)[0]
    fine = hic_vectorized(half_sine(fine_t, 0.005, duration, peak), fine_dt)[0]
    assert coarse == pytest.approx(fine, rel=0.02)


def test_vectorized_matches_bruteforce_on_dataset():
    _, accel = make_dataset(n_impacts=40, seed=3)
    fast, i1, i2 = hic_vectorized(accel, DT)
    for k in range(accel.shape[1]):
        ref, ri, rj = hic_bruteforce(accel[:, k], DT)
        assert fast[k] == pytest.approx(ref, rel=1e-9)
        assert (i1[k], i2[k]) == (ri, rj)


def test_zero_signal_gives_zero():
    assert hic_vectorized(np.zeros(160), DT)[0] == 0.0
