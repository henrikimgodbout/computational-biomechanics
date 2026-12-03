"""Run the static cutting-posture analysis for all three postures and make figures.

Run from the repository root:
    python acl/run_acl.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acl_model import (BODY_MASS_KG, FS_HZ, G, analyse_trial, load_trial, muscle_forces_numeric,
                       original_report_inputs)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
FIG = ROOT / "figures"
TRIALS = {"normal": "normal_cut.txt", "upright": "upright_cut.txt", "low": "low_cut.txt"}
REPORTED_MOMENT = {"normal": 424.9, "upright": 163.4, "low": 449.1}  # original report, N*m
COLORS = {"normal": "#1f4e79", "upright": "#2a9d8f", "low": "#e76f51"}


def main() -> None:
    FIG.mkdir(exist_ok=True)
    bw = BODY_MASS_KG * G
    results = {p: analyse_trial(DATA / f, p) for p, f in TRIALS.items()}

    print(f"Body weight: {bw:.1f} N\n")
    header = f"{'Posture':8} {'Fz (N)':>8} {'Fz/BW':>6} {'COPx (m)':>9} {'COPy (m)':>9} " \
             f"{'angle':>6} {'lever (m)':>9} {'M_ext (N*m)':>11} {'F_VL (N)':>9} {'F_BF (N)':>9}"
    print(header)
    for p, r in results.items():
        print(f"{p:8} {r.mean['Fz']:8.1f} {r.mean['Fz'] / bw:6.2f} {r.cop_x_m:9.3f} {r.cop_y_m:9.3f} "
              f"{r.shank_angle_deg:6.1f} {r.lever_arm_m:9.3f} {r.external_moment_nm:11.1f} "
              f"{r.f_vl_n:9.0f} {r.f_bf_n:9.0f}")
        num = muscle_forces_numeric(r.external_moment_nm)
        assert np.allclose(num, (r.f_vl_n, r.f_bf_n), rtol=1e-4), "closed form and SLSQP disagree"

    print("\nValues the original report used (first 500 samples, before stepping on the plate):")
    for p, f in TRIALS.items():
        o = original_report_inputs(DATA / f)
        print(f"  {p:8} channel 2 = {o['Fy_as_reported_kN']:+.3f}, channel 4 = {o['Mx_as_reported']:+.3f}, "
              f"channel 6 = {o['Mz_as_reported']:+.3f};  vertical force at that time = {o['Fz_actual_N']:+.1f} N")

    # Figure 1: vertical force traces with analysis windows
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for ax, (p, f) in zip(axes, TRIALS.items()):
        data = load_trial(DATA / f)
        r = results[p]
        ax.plot(np.arange(len(data)) / FS_HZ, data[:, 2], color=COLORS[p], lw=1)
        ax.axvspan(r.window[0] / FS_HZ, r.window[1] / FS_HZ, color="#f4a261", alpha=0.4,
                   label="steadiest loaded second (used here)")
        ax.axvspan(0, 0.5, color="#9aa5b1", alpha=0.4, label="first 0.5 s (used in original report)")
        ax.axhline(bw, color="k", ls=":", lw=1, label="body weight")
        ax.set_ylabel("Fz (N)")
        ax.set_title(f"{p.capitalize()} cut", fontsize=10, loc="left")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(FIG / "acl_force_windows.png", dpi=150)
    plt.close(fig)

    # Figure 2: external knee moment, re-analysis vs original report
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(3)
    names = list(TRIALS)
    ax.bar(x - 0.2, [REPORTED_MOMENT[p] for p in names], 0.4, color="#9aa5b1", label="Original report")
    ax.bar(x + 0.2, [results[p].external_moment_nm for p in names], 0.4,
           color=[COLORS[p] for p in names], label="Re-analysis")
    ax.set_xticks(x, [f"{p.capitalize()}\n({results[p].shank_angle_deg:.0f}°)" for p in names])
    ax.set_ylabel("External knee moment (N·m)")
    ax.set_title("Upright shank still gives the lowest knee moment")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "acl_knee_moment.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
