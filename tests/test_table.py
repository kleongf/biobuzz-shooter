import math

import numpy as np
import pytest

from biobuzz import sim, table
from biobuzz.cli import main
from biobuzz.lookup import robot_spot

T = table.load()


@pytest.mark.parametrize("ball", ["pollen", "nectar"])
def test_table_shot_lands_in_the_opening_near_the_aim_point(ball):
    b = T[ball]
    d = float(b.dist_in[len(b.dist_in) // 2])
    s = b.shot(d)
    hive = sim.Hive()
    W = sim.World(ball=sim.POLLEN if ball == "pollen" else sim.NECTAR, hive=hive)
    robot = robot_spot(table.floor_aim_point("red", "rear")[:2], d, 0.0)
    crossed, u, w, clr, *_ = sim.nominal_crossing(W, robot, np.array([s.hood_deg]), np.array([s.rps]))
    assert crossed[0] and clr[0] > 0
    assert abs(w[0] - hive.aim_w_in) < 2.0


def test_shot_interpolates_between_rows():
    b = T["pollen"]
    d0, d1 = b.dist_in[2], b.dist_in[3]
    mid = b.shot((d0 + d1) / 2)
    assert math.isclose(mid.rps, (b.rps[2] + b.rps[3]) / 2)
    assert math.isclose(mid.sigma_rps, 0.03 * mid.rps)


def test_out_of_range_and_unreachable_fixed_hood_raise():
    b = T["pollen"]
    with pytest.raises(ValueError, match="outside the table"):
        b.shot(b.dist_in[0] - 5)
    with pytest.raises(ValueError, match="cannot reach"):
        b.shot(b.dist_in[0], fixed_hood=True)


def test_cli_shot_from_field_position(capsys):
    assert main(["shot", "--at", "-12.75", "52", "--ball", "nectar"]) == 0
    out = capsys.readouterr().out
    assert "to the floor aim point" in out and "NECTAR" in out and "RPS" in out
