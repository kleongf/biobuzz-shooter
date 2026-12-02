import numpy as np

from biobuzz.sim import IN, Hive, Shooter
from biobuzz.table import floor_aim_point


def test_opening_matches_manual_heights():
    h = Hive()
    assert abs(h.P0[2] / IN - 53.5) < 0.05
    assert abs((h.point(0, 14.0) / IN)[2] - 65.6) < 0.1


def test_dual_wheel_exit_speed_is_wheel_surface_speed_times_efficiency():
    s = Shooter()
    assert np.isclose(s.exit_speed(30.0), 0.85 * np.pi * 0.072 * 30.0)


def test_floor_aim_points_mirror_across_alliances_and_facings():
    red_rear = floor_aim_point("red", "rear")
    blue_aud = floor_aim_point("blue", "audience")
    assert red_rear[0] == -blue_aud[0] and red_rear[1] == -blue_aud[1]
    assert abs(red_rear[1] - 15.9) < 0.1 and abs(red_rear[2] - 59.3) < 0.1
