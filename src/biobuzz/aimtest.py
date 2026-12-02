"""
Does the best aim point on the CELL opening depend on the approach angle?

For each robot spot (distance d from the default floor aim point, approach
angle phi off the opening's facing direction), search over aim points (u, w)
on the opening face and hood angles. For each (aim, hood) the RPS is set so the
noise-free shot crosses the opening exactly at the aim point, with the turret
yawed at that aim point. Each candidate gets a Monte Carlo P(score) with common
random numbers. The best candidate and the current fixed aim (u=0, w=6.7) are
then re-scored on fresh noise, so the reported gain is not inflated by picking
the luckiest of hundreds of candidates.

u > 0 is toward the robot's side of the opening (the near side); w is inches
up the opening face from the bottom lip.

Run: biobuzz aim-test [--quick] [--out DIR]
"""

import csv
import os

import numpy as np

from . import sim
from .sim import IN, POLLEN, NECTAR, World, Hive
from .lookup import robot_spot, on_field

DISTS = [20.0, 32.0, 44.0, 56.0]
PHIS = [0.0, 15.0, 30.0, 45.0, 60.0]
FIXED_AIM = (0.0, 6.7)


def shoot(W, nominal_xy, true_xy, targets, th, rps, head_err=None):
    """Per-shot arrays (metres / rad). Turret yaws from the believed position
    `nominal_xy` at `targets`; the ball launches from `true_xy`."""
    yaw = np.arctan2(targets[:, 1] - nominal_xy[:, 1], targets[:, 0] - nominal_xy[:, 0])
    if head_err is not None:
        yaw = yaw + head_err
    p0, v0, ax, om = sim.launch_state(true_xy, yaw, th, rps, W.ball, W.shooter)
    crossed, pc, vc, tc, zmax = sim.fly(p0, v0, ax, om, W.ball, W.aero, W.hive)
    rel = pc - W.hive.P0
    return crossed, pc, vc, rel @ W.hive.u / IN, rel @ W.hive.w / IN, zmax / IN


def rps_to_hit(W, robot_xy_m, aims, th, lo=10.0, hi=110.0, iters=22):
    """Bisection on RPS, vectorised over candidates (aims (K,2) in inches, th (K,) rad)."""
    K = len(th)
    tg = np.array([W.hive.point(u, w) for u, w in aims])
    xy = np.broadcast_to(robot_xy_m, (K, 2)).copy()
    lo_v, hi_v = np.full(K, lo), np.full(K, hi)
    for _ in range(iters):
        mid = 0.5 * (lo_v + hi_v)
        crossed, _, _, _, wv, _ = shoot(W, xy, xy, tg, th, mid)
        too_low = ~crossed | (wv < aims[:, 1])
        lo_v = np.where(too_low, mid, lo_v)
        hi_v = np.where(too_low, hi_v, mid)
    rps = 0.5 * (lo_v + hi_v)
    crossed, _, _, uv, wv, apex = shoot(W, xy, xy, tg, th, rps)
    clr = W.hive.edge_clearance(uv * IN, wv * IN) / IN
    ok = crossed & (np.abs(wv - aims[:, 1]) < 0.3) & (np.abs(uv - aims[:, 0]) < 0.3) \
        & (clr >= 0) & (apex <= sim.MAX_APEX_IN)
    return rps, ok


def mc(W, robot_xy_m, aims, th, rps, z, chunk=60):
    """P(score) per candidate, common random numbers z (N,4)."""
    nz, N, K = W.noise, len(z), len(th)
    P = np.zeros(K)
    for s in range(0, K, chunk):
        sl = slice(s, min(K, s + chunk))
        k = sl.stop - sl.start
        zz = np.tile(z, (k, 1))
        nominal = np.broadcast_to(robot_xy_m, (k * N, 2))
        true_xy = nominal + zz[:, :2] * nz.pos_sigma_in * IN
        tg = np.repeat(np.array([W.hive.point(u, w) for u, w in aims[sl]]), N, axis=0)
        crossed, pc, vc, uv, wv, _ = shoot(
            W, nominal, true_xy, tg, np.repeat(th[sl], N),
            np.repeat(rps[sl], N) * (1 + nz.rps_sigma_frac * zz[:, 3]),
            head_err=np.radians(nz.heading_sigma_deg) * zz[:, 2])
        entered = crossed & (W.hive.edge_clearance(uv * IN, wv * IN) >= W.ball.r)
        score = np.zeros(len(entered), bool)
        idx = np.where(entered)[0]
        score[idx] = sim.retained(pc[idx], vc[idx], W.ball, W.hive, W.cell)
        P[sl] = score.reshape(k, N).mean(axis=1)
    return P


def run_spot(W, robot_in, us, ws, thetas, z_search, z_check):
    U, Wg, TH = np.meshgrid(us, ws, thetas, indexing="ij")
    aims = np.column_stack([U.ravel(), Wg.ravel()])
    fixed = np.column_stack([np.full(len(thetas), FIXED_AIM[0]), np.full(len(thetas), FIXED_AIM[1])])
    aims = np.vstack([aims, fixed])
    th = np.radians(np.concatenate([TH.ravel(), thetas]))
    robot_m = np.asarray(robot_in) * IN
    rps, ok = rps_to_hit(W, robot_m, aims, th)
    P = np.zeros(len(th))
    if ok.any():
        P[ok] = mc(W, robot_m, aims[ok], th[ok], rps[ok], z_search)
    n_grid = U.size
    surf = P[:n_grid].reshape(U.shape).max(axis=2)          # best hood per (u, w)
    i_best = int(np.argmax(P[:n_grid]))
    i_fix = n_grid + int(np.argmax(P[n_grid:]))
    # Fresh noise for an unbiased comparison of the two winners.
    Pc = mc(W, robot_m, aims[[i_best, i_fix]], th[[i_best, i_fix]], rps[[i_best, i_fix]], z_check)
    return dict(best_u=aims[i_best, 0], best_w=aims[i_best, 1], best_th=np.degrees(th[i_best]),
                best_rps=rps[i_best], fix_th=np.degrees(th[i_fix]), fix_rps=rps[i_fix],
                P_best=Pc[0], P_fix=Pc[1], surf=surf)


def main(quick, out):
    os.makedirs(out, exist_ok=True)
    hive = Hive()
    tgt_xy = hive.point(0.0, hive.aim_w_in)[:2] / IN
    if quick:
        us, ws, thetas, n_s, n_c = np.arange(-3, 3.1, 1.5), np.arange(3, 10.1, 1.5), np.arange(44, 85, 6.0), 150, 400
        dists, phis = [32.0], [0.0, 30.0, 60.0]
    else:
        us, ws, thetas, n_s, n_c = np.arange(-3, 3.1, 1.0), np.arange(3, 10.1, 1.0), np.arange(40, 85, 3.0), 300, 2000
        dists, phis = DISTS, PHIS
    rng = np.random.default_rng(5)
    z_search, z_check = rng.standard_normal((n_s, 4)), rng.standard_normal((n_c, 4))
    rows, surfs = [], {}
    for ball in (POLLEN, NECTAR):
        W = World(ball=ball, hive=hive)
        print(f"\n=== {ball.name}: best aim vs approach angle (u>0 = near side, w = in up the face) ===")
        print("  dist  phi | best aim u    w  (height) hood  RPS  | P best  P fixed(0, 6.7)  gain")
        for d in dists:
            for phi in phis:
                robot = robot_spot(tgt_xy, d, phi)
                if not on_field(robot):
                    continue
                r = run_spot(W, robot, us, ws, thetas, z_search, z_check)
                h = (hive.point(0, r["best_w"]) / IN)[2]
                print(f"  {d:4.0f} {phi:4.0f} |    {r['best_u']:+5.1f} {r['best_w']:5.1f} ({h:4.1f})  {r['best_th']:4.0f} "
                      f"{r['best_rps']:5.1f} |  {r['P_best']:.3f}   {r['P_fix']:.3f}   {r['P_best']-r['P_fix']:+.3f}", flush=True)
                surfs[(ball.name, d, phi)] = r.pop("surf")
                rows.append(dict(ball=ball.name, dist_in=d, approach_deg=phi, **{k: float(v) for k, v in r.items()}))
    with open(os.path.join(out, "aim_vs_angle.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    plot(surfs, us, ws, hive, out)


def plot(surfs, us, ws, hive, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    keys = [k for k in surfs if k[0] == "POLLEN" and k[1] == 32.0 and k[2] in (0.0, 30.0, 60.0)] or list(surfs)[:3]
    fig, axs = plt.subplots(1, len(keys), figsize=(5.5 * len(keys), 4.8), squeeze=False)
    for ax, k in zip(axs[0], keys):
        im = ax.pcolormesh(us, ws, surfs[k].T, cmap="viridis", vmin=0.5, vmax=1, shading="nearest")
        ax.add_patch(Polygon(np.array(hive.pentagon_in), closed=True, fill=False, ec="w", lw=1.5))
        j = np.unravel_index(np.argmax(surfs[k]), surfs[k].shape)
        ax.plot(us[j[0]], ws[j[1]], "r*", ms=14, label="best")
        ax.plot(*FIXED_AIM, "w+", ms=14, mew=2, label="fixed aim")
        ax.set_xlim(-10.5, 10.5); ax.set_ylim(-0.5, 14.5); ax.set_aspect("equal")
        ax.set_title(f"{k[0]} d={k[1]:.0f} in, {k[2]:.0f} deg off-axis")
        ax.set_xlabel("u (in), + = near side"); ax.set_ylabel("w (in up the face)")
        ax.legend(fontsize=8)
        fig.colorbar(im, ax=ax, label="P(score), best hood")
    fig.tight_layout(); fig.savefig(os.path.join(out, "7_aim_vs_angle.png"), dpi=130)
    print(f"\nWrote {out}/aim_vs_angle.csv and {out}/7_aim_vs_angle.png")


