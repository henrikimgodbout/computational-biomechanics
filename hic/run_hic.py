"""Compute HIC for every synthetic impact, compare both implementations and make figures.

Run from the repository root:
    python hic/run_hic.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hic import hic_bruteforce, hic_vectorized
from synthetic import FS_HZ, make_dataset

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
THRESHOLD = 100.0  # HIC value used as a flag in the original assignment


def main() -> None:
    FIG.mkdir(exist_ok=True)
    dt = 1.0 / FS_HZ
    t, accel = make_dataset()
    n_samples, n_impacts = accel.shape
    print(f"Synthetic dataset: {n_impacts} impacts x {n_samples} samples at {FS_HZ:.0f} Hz")

    start = time.perf_counter()
    brute = np.array([hic_bruteforce(accel[:, k], dt)[0] for k in range(n_impacts)])
    t_brute = time.perf_counter() - start

    start = time.perf_counter()
    fast, i1, i2 = hic_vectorized(accel, dt)
    t_fast = time.perf_counter() - start

    max_diff = np.max(np.abs(brute - fast) / np.maximum(brute, 1e-12))
    flagged = int(np.sum(fast > THRESHOLD))
    print(f"Brute-force loop : {t_brute:8.3f} s")
    print(f"Vectorized       : {t_fast:8.3f} s  ({t_brute / t_fast:,.0f}x faster)")
    print(f"Largest relative difference between methods: {max_diff:.2e}")
    print(f"Impacts with HIC > {THRESHOLD:.0f}: {flagged} of {n_impacts}")

    # Figure 1: one example impact with its HIC window
    k = int(np.argmax(fast))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(t * 1000, accel[:, k], color="#1f4e79", lw=1.5)
    ax.axvspan(t[i1[k]] * 1000, t[i2[k]] * 1000, color="#f4a261", alpha=0.35,
               label=f"HIC window ({(i2[k] - i1[k]) * dt * 1000:.1f} ms)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Resultant acceleration (g)")
    ax.set_title(f"Synthetic impact #{k}: HIC = {fast[k]:.0f}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "hic_example_impact.png", dpi=150)
    plt.close(fig)

    # Figure 2: distribution of HIC values
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(fast, bins=60, color="#1f4e79")
    ax.axvline(THRESHOLD, color="#c0392b", ls="--", label=f"HIC = {THRESHOLD:.0f}")
    ax.set_yscale("log")
    ax.set_xlabel("HIC (36 ms window)")
    ax.set_ylabel("Number of impacts")
    ax.set_title(f"{n_impacts} synthetic impacts: {flagged} above {THRESHOLD:.0f}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "hic_distribution.png", dpi=150)
    plt.close(fig)

    # Figure 3: runtime comparison
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Brute-force loop", "Vectorized"], [t_brute, t_fast], color=["#9aa5b1", "#1f4e79"])
    ax.bar_label(bars, labels=[f"{t_brute:.2f} s", f"{t_fast:.3f} s"])
    ax.set_ylabel("Runtime for all impacts (s)")
    ax.set_title("Same results, different algorithm")
    fig.tight_layout()
    fig.savefig(FIG / "hic_runtime.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
