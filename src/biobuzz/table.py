"""Read a lookup table written by `biobuzz build-table` and answer shot queries."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from .sim import IN, Hive

ALLIANCE_X_IN = {"red": -12.75, "blue": 12.75}
FACING_SIGN = {"rear": 1.0, "audience": -1.0}
RPS_SIGMA_FRAC = 0.03


@dataclass(frozen=True)
class Shot:
    hood_deg: float
    rps: float
    sigma_rps: float
    p_score: float


@dataclass(frozen=True)
class BallTable:
    """One ball's table, sorted by distance. NaN fixed_rps marks distances the
    fixed hood cannot reach."""
    dist_in: np.ndarray
    hood_deg: np.ndarray
    rps: np.ndarray
    p_score: np.ndarray
    fixed_hood_deg: float
    fixed_rps: np.ndarray
    fixed_p: np.ndarray

    def shot(self, dist_in: float, fixed_hood: bool = False) -> Shot:
        lo, hi = self.dist_in[0], self.dist_in[-1]
        if not lo <= dist_in <= hi:
            raise ValueError(f"distance {dist_in:.1f} in is outside the table ({lo:.0f}-{hi:.0f} in)")
        if fixed_hood:
            ok = np.isfinite(self.fixed_rps)
            d = self.dist_in[ok]
            if not d.size or not d[0] <= dist_in <= d[-1]:
                raise ValueError(f"the fixed {self.fixed_hood_deg:.0f} deg hood cannot reach the CELL "
                                 f"from {dist_in:.1f} in (reachable {d[0]:.0f}-{d[-1]:.0f} in)")
            rps = float(np.interp(dist_in, d, self.fixed_rps[ok]))
            return Shot(self.fixed_hood_deg, rps, RPS_SIGMA_FRAC * rps,
                        float(np.interp(dist_in, d, self.fixed_p[ok])))
        rps = float(np.interp(dist_in, self.dist_in, self.rps))
        return Shot(float(np.interp(dist_in, self.dist_in, self.hood_deg)), rps,
                    RPS_SIGMA_FRAC * rps, float(np.interp(dist_in, self.dist_in, self.p_score)))


def default_table_path() -> Path:
    return Path(str(resources.files("biobuzz") / "data" / "lookup_table.csv"))


def load(path: str | Path | None = None) -> dict[str, BallTable]:
    """CSV rows are one per (ball, distance, approach angle); P(score) is
    averaged over the approach angles at each distance."""
    rows = list(csv.DictReader(open(path or default_table_path(), newline="")))
    tables = {}
    for ball in sorted({r["ball"] for r in rows}):
        by_d: dict[float, list[dict]] = {}
        for r in rows:
            if r["ball"] == ball:
                by_d.setdefault(float(r["dist_in"]), []).append(r)
        ds = sorted(d for d, rs in by_d.items() if math.isfinite(float(rs[0]["best_rps"])))

        def first(key):
            return np.array([float(by_d[d][0][key]) for d in ds])

        def mean(key):
            return np.array([np.mean([float(r[key]) for r in by_d[d]]) for d in ds])

        tables[ball.lower()] = BallTable(
            dist_in=np.array(ds), hood_deg=first("best_hood_deg"), rps=first("best_rps"),
            p_score=mean("best_P"), fixed_hood_deg=float(by_d[ds[0]][0]["fixed_hood_deg"]),
            fixed_rps=first("fixed_rps"), fixed_p=mean("fixed_P"))
    return tables


def floor_aim_point(alliance: str, facing: str, hive: Hive | None = None) -> tuple[float, float, float]:
    """(x, y) of the turret aim point projected onto the TILES, and its height,
    in inches. Origin at field centre, +x toward the blue wall, +y away from
    the audience. `facing` is the wall the raised CELL opens toward."""
    hive = hive or Hive()
    p = hive.point(0.0, hive.aim_w_in) / IN
    return ALLIANCE_X_IN[alliance], FACING_SIGN[facing] * float(p[1]), float(p[2])


def distance_to_aim(shooter_xy_in: tuple[float, float], alliance: str, facing: str) -> float:
    x, y, _ = floor_aim_point(alliance, facing)
    return math.hypot(shooter_xy_in[0] - x, shooter_xy_in[1] - y)
