import sys
from pathlib import Path

import numpy as np
import pytest

ACL = Path(__file__).resolve().parents[1] / "acl"
sys.path.insert(0, str(ACL))

from acl_model import (analyse_trial, external_knee_moment, muscle_forces,  # noqa: E402
                       muscle_forces_numeric, original_report_inputs)


def test_closed_form_matches_numeric_optimisation():
    for moment in (50.0, 200.0, 450.0):
        assert np.allclose(muscle_forces(moment), muscle_forces_numeric(moment), rtol=1e-4)


def test_moment_equilibrium_is_satisfied():
    f_vl, f_bf = muscle_forces(200.0)
    assert 0.040 * f_vl - 0.026 * f_bf == pytest.approx(200.0)
    assert f_bf == pytest.approx(0.2 * f_vl)


def test_vertical_shank_has_no_lever_arm():
    lever, moment = external_knee_moment(700.0, 90.0)
    assert lever == pytest.approx(0.0, abs=1e-12)
    assert moment == pytest.approx(0.0, abs=1e-9)


def test_original_report_values_come_from_unloaded_samples():
    # The report's averaged "vertical force" for the normal cut was -1.257 kN.
    o = original_report_inputs(ACL / "data" / "normal_cut.txt")
    assert o["Fy_as_reported_kN"] == pytest.approx(-1.257, abs=0.005)
    assert abs(o["Fz_actual_N"]) < 5  # nobody on the plate yet


@pytest.mark.parametrize("posture,file", [("normal", "normal_cut.txt"),
                                          ("upright", "upright_cut.txt"),
                                          ("low", "low_cut.txt")])
def test_loaded_window_is_on_the_plate(posture, file):
    r = analyse_trial(ACL / "data" / file, posture)
    assert 0.5 < r.mean["Fz"] / (81.4 * 9.81) < 1.05
    assert abs(r.cop_x_m) < 0.3 and abs(r.cop_y_m) < 0.3  # COP lies on the plate
