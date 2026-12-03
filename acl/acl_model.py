"""Static cutting-posture knee loading from force-plate data.

Re-analysis of a BMEG 330 (UBC) group project. One participant held three
static cutting postures on a force plate (normal, upright and low cut).
For each posture this module:

1. loads the six force-plate channels,
2. finds the steadiest loaded window,
3. averages the forces and moments over that window,
4. computes the centre of pressure (COP),
5. estimates the external knee moment from the vertical ground reaction force
   and the shank angle, and
6. estimates quadriceps (vastus lateralis) and hamstring (biceps femoris long
   head) forces with a two-muscle optimisation.

Assumptions are stated in the README and in each function. The text files are
exports from an AMTI BP400600 force plate sampled at 1000 Hz, with channels
[Fx, Fy, Fz, Mx, My, Mz] in N and N*m and Fz vertical. This was confirmed
against the plate's original .bsf recordings, which store the same samples in
lb and in-lb (the .txt values are the .bsf values x 4.448 and x 0.1130).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

G = 9.81  # m/s^2
BODY_MASS_KG = 81.4
SEGMENT_LENGTH_M = 0.54  # measured shank-foot length
SHANK_ANGLE_DEG = {"normal": 54.0, "upright": 77.4, "low": 37.3}  # measured from posture photos
R_VL_M = 0.040  # quadriceps (patellar tendon) moment arm, Krevolin et al. 2004
R_BF_M = 0.026  # hamstring moment arm, Yu et al. 1999
COACTIVATION = 0.20  # hamstring force >= 20% of quadriceps force

CHANNELS = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
FS_HZ = 1000.0  # sampling rate from the .bsf file header


@dataclass
class TrialResult:
    posture: str
    window: tuple[int, int]
    mean: dict[str, float]
    cop_x_m: float
    cop_y_m: float
    shank_angle_deg: float
    lever_arm_m: float
    external_moment_nm: float
    f_vl_n: float
    f_bf_n: float


def load_trial(path: str | Path) -> np.ndarray:
    """Return an (n_samples, 6) array, dropping trailing all-zero rows."""
    data = np.loadtxt(path, delimiter=",")
    recorded = ~np.all(data == 0, axis=1)
    last = np.max(np.nonzero(recorded)[0]) + 1
    return data[:last]


def steadiest_window(fz: np.ndarray, body_weight_n: float, length: int = 1000,
                     min_fraction: float = 0.5) -> tuple[int, int]:
    """Start/end indices of the `length`-sample window with the least variation in Fz,
    among windows where Fz stays above `min_fraction` of body weight (participant on the plate)."""
    loaded = fz > min_fraction * body_weight_n
    best, best_std = None, np.inf
    for start in range(0, fz.size - length, length // 10):
        stop = start + length
        if not loaded[start:stop].all():
            continue
        s = fz[start:stop].std()
        if s < best_std:
            best, best_std = (start, stop), s
    if best is None:
        raise ValueError("No loaded window found")
    return best


def centre_of_pressure(mean: dict[str, float]) -> tuple[float, float]:
    """COP on the plate surface (plate origin, surface offset assumed 0):
    x = -My / Fz,  y = Mx / Fz."""
    return -mean["My"] / mean["Fz"], mean["Mx"] / mean["Fz"]


def external_knee_moment(fz_n: float, shank_angle_deg: float,
                         segment_length_m: float = SEGMENT_LENGTH_M) -> tuple[float, float]:
    """Sagittal-plane external knee moment from the vertical ground reaction force.

    The shank-foot segment is modelled as a rigid link from the ground contact
    to the knee, inclined at `shank_angle_deg` to the ground. The vertical GRF
    acts at the contact point, so its lever arm about the knee is the horizontal
    distance L * cos(theta). Returns (lever_arm_m, moment_nm).
    """
    lever = segment_length_m * np.cos(np.deg2rad(shank_angle_deg))
    return lever, abs(fz_n) * lever


def muscle_forces(moment_nm: float, r_vl: float = R_VL_M, r_bf: float = R_BF_M,
                  coactivation: float = COACTIVATION) -> tuple[float, float]:
    """Minimise F_VL^2 + F_BF^2 subject to r_VL*F_VL - r_BF*F_BF = M,
    F_BF >= c*F_VL and both forces >= 0.

    The unconstrained minimum would need a negative hamstring force, so the
    co-activation constraint is active and the solution has a closed form:
    F_VL = M / (r_VL - c*r_BF), F_BF = c*F_VL.
    """
    f_vl = moment_nm / (r_vl - coactivation * r_bf)
    return f_vl, coactivation * f_vl


def muscle_forces_numeric(moment_nm: float, r_vl: float = R_VL_M, r_bf: float = R_BF_M,
                          coactivation: float = COACTIVATION) -> tuple[float, float]:
    """Same optimisation solved numerically (SLSQP), used to check the closed form."""
    cons = [
        {"type": "eq", "fun": lambda f: r_vl * f[0] - r_bf * f[1] - moment_nm},
        {"type": "ineq", "fun": lambda f: f[1] - coactivation * f[0]},
    ]
    res = minimize(lambda f: f[0] ** 2 + f[1] ** 2, x0=[1000.0, 200.0], method="SLSQP",
                   bounds=[(0, None), (0, None)], constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 500})
    return float(res.x[0]), float(res.x[1])


def analyse_trial(path: str | Path, posture: str, body_mass_kg: float = BODY_MASS_KG) -> TrialResult:
    data = load_trial(path)
    bw = body_mass_kg * G
    start, stop = steadiest_window(data[:, 2], bw)
    mean = dict(zip(CHANNELS, data[start:stop].mean(axis=0)))
    cop_x, cop_y = centre_of_pressure(mean)
    angle = SHANK_ANGLE_DEG[posture]
    lever, moment = external_knee_moment(mean["Fz"], angle)
    f_vl, f_bf = muscle_forces(moment)
    return TrialResult(posture, (start, stop), mean, cop_x, cop_y, angle, lever, moment, f_vl, f_bf)


def original_report_inputs(path: str | Path, n_samples: int = 500) -> dict[str, float]:
    """Average of the first `n_samples` rows, read the way the original report read them
    (channel 2 as vertical force in kN, channels 4 and 6 as Mx and Mz).

    These samples were recorded before the participant stepped onto the plate,
    which is why they reproduce the report's values (for example -1.257 kN for
    the normal cut) while being close to zero load.
    """
    data = load_trial(path)[:n_samples]
    m = data.mean(axis=0)
    return {"Fy_as_reported_kN": m[1], "Mx_as_reported": m[3], "Mz_as_reported": m[5],
            "Fz_actual_N": m[2]}
