"""
Distance-based lookup table for the BioBuzz shooter.

1. The turret aims at a fixed point on the CELL opening (Hive.aim_w_in up the
   face, centred across it). Projected straight down, that is a floor point.
2. For each horizontal distance from the shooter to that floor point, the
   Monte Carlo optimiser picks the best hood angle and flywheel RPS
   (adjustable hood). A fixed-hood column gives RPS at the single hood angle
   with the best average P(score) over all distances.
3. Each table is then re-checked from off-axis approach angles, looking up
   only by distance, to see whether distance alone is enough.

Run: biobuzz build-table [--quick] [--out DIR]
"""

import csv
import os

import numpy as np

from . import sim
from .sim import IN, POLLEN, NECTAR, World, Hive

APPROACH_DEG = [0.0, 20.0, 40.0, 60.0]
FIELD_HALF_IN, ROBOT_HALF_IN = 72.0, 9.0


def robot_spot(target_xy_in, d, phi_deg):
    """Launch point at horizontal distance d from the floor aim point,
    phi degrees off the opening's facing direction (+y)."""
    phi = np.radians(phi_deg)
    return target_xy_in + d * np.array([np.sin(phi), np.cos(phi)])


def on_field(p):
    lim = FIELD_HALF_IN - ROBOT_HALF_IN
    in_frame = (abs(p[0]) < 24.7 + ROBOT_HALF_IN) and (abs(p[1]) < 19.5 + ROBOT_HALF_IN)
    return abs(p[0]) <= lim and abs(p[1]) <= lim and not in_frame


def spots_at(tgt_xy, d):
    """Every on-field launch spot at distance d, one per approach angle."""
    return [(phi, robot_spot(tgt_xy, d, phi)) for phi in APPROACH_DEG if on_field(robot_spot(tgt_xy, d, phi))]


def optimise_robust(W, spots, thetas, rps_scan, n_mc, n_rps, z):
    """Best (hood angle, RPS) for one distance, scored by mean P(score) over
    every approach spot at that distance, since the lookup only knows distance."""
    cand_t, cand_r = [], []
    for th in thetas:
        lo, hi = np.inf, -np.inf
        for _, robot in spots:
            c, _, _, clr, _, _, apex = sim.nominal_crossing(W, robot, np.full(len(rps_scan), th), rps_scan)
            good = rps_scan[c & (clr >= 0) & (apex <= sim.MAX_APEX_IN)]
            if len(good):
                lo, hi = min(lo, good.min()), max(hi, good.max())
        if not np.isfinite(lo):
            continue
        span = max(hi - lo, 1.0)
        cand_t.append(np.full(n_rps, th))
        cand_r.append(np.linspace(lo - 0.15 * span, hi + 0.15 * span, n_rps))
    if not cand_t:
        return None
    ct, cr = np.concatenate(cand_t), np.concatenate(cand_r)
    P = np.mean([sim.monte_carlo(W, robot, ct, cr, z)[0] for _, robot in spots], axis=0)
    per_theta = {}
    for th in np.unique(ct):
        m = ct == th
        Ps = sim.smooth(P[m])
        j = int(np.argmax(Ps))
        per_theta[float(th)] = (float(cr[m][j]), float(Ps[j]), 0.0)
    th = max(per_theta, key=lambda k: per_theta[k][1])
    return dict(theta=th, rps=per_theta[th][0], P=per_theta[th][1], per_theta=per_theta)


def main(quick, out):
    os.makedirs(out, exist_ok=True)
    hive = Hive()
    T = hive.point(0.0, hive.aim_w_in) / IN
    print(f"Turret aim point: {hive.aim_w_in:.1f} in up the opening face, {T[2]:.1f} in above TILES")
    print("Floor aim points (origin = field centre; +x toward blue wall, +y away from audience):")
    for hx, name in ((-12.75, "red "), (12.75, "blue")):
        for sgn, side in ((1, "up-CELL faces REAR wall    "), (-1, "up-CELL faces AUDIENCE wall")):
            print(f"   {name} HIVE, {side}: ({hx:+.2f}, {sgn*T[1]:+.2f}) in")

    if quick:
        dists, thetas, rps_scan, n_mc, n_rps, n_chk = np.arange(14, 81, 6.0), np.arange(20, 86, 3.0), np.arange(15, 150, 1.0), 150, 12, 200
    else:
        dists, thetas, rps_scan, n_mc, n_rps, n_chk = np.arange(14, 81, 2.0), np.arange(20, 86, 2.0), np.arange(15, 150, 0.5), 300, 16, 400
    tgt_xy = T[:2]
    rng = np.random.default_rng(11)
    z_opt = rng.standard_normal((n_mc, 4))
    z_chk = rng.standard_normal((n_chk, 4))

    rows, tables = [], {}
    for ball in (POLLEN, NECTAR):
        W = World(ball=ball, hive=hive)
        best = []
        for d in dists:
            spots = spots_at(tgt_xy, d)
            if not spots:
                continue
            phi = "/".join(f"{p:.0f}" for p, _ in spots)
            r = optimise_robust(W, spots, thetas, rps_scan, n_mc, n_rps, z_opt)
            if r is None:
                best.append(dict(d=d, phi=phi, r=None))
                continue
            best.append(dict(d=d, phi=phi, r=r))
            print(f"  {ball.name} d={d:4.0f}  approaches {phi} deg: {r['theta']:.0f} deg {r['rps']:.1f} RPS  P={r['P']:.2f}", flush=True)

        # Fixed hood: the angle with the best mean P over all distances (missing -> 0).
        feas = [b for b in best if b["r"]]
        allth = sorted(set().union(*[set(b["r"]["per_theta"]) for b in feas]))
        mean_p = {th: np.mean([b["r"]["per_theta"].get(th, (np.nan, 0.0, 0.0))[1] if b["r"] else 0.0
                               for b in best]) for th in allth}
        th_fix = max(mean_p, key=mean_p.get)
        tables[ball.name] = dict(best=best, th_fix=th_fix, mean_p=mean_p[th_fix])

        for b in best:
            r = b["r"]
            fixed = r["per_theta"].get(th_fix) if r else None
            b["fixed_rps"] = fixed[0] if fixed else np.nan
            for phi in APPROACH_DEG:
                robot = robot_spot(tgt_xy, b["d"], phi)
                if not on_field(robot):
                    continue
                Pa = sim.monte_carlo(W, robot, np.array([r["theta"]]), np.array([r["rps"]]), z_chk)[0][0] if r else 0.0
                Pf = sim.monte_carlo(W, robot, np.array([th_fix]), np.array([fixed[0]]), z_chk)[0][0] if fixed else 0.0
                rows.append(dict(ball=ball.name, dist_in=b["d"], approach_deg=phi,
                                 robot_x=robot[0], robot_y=robot[1],
                                 best_hood_deg=r["theta"] if r else np.nan, best_rps=r["rps"] if r else np.nan,
                                 best_sigma_rps=0.03 * r["rps"] if r else np.nan,
                                 best_P=Pa, fixed_hood_deg=th_fix, fixed_rps=b["fixed_rps"], fixed_P=Pf))

    with open(os.path.join(out, "lookup_table.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    for name, t in tables.items():
        print(f"\n=== {name} lookup (distance = horizontal, shooter -> floor aim point) ===")
        print(f" dist | BEST: hood   RPS  (1 sigma)  P  | FIXED {t['th_fix']:.0f} deg: RPS  P   | approaches (mean P)")
        for b in t["best"]:
            r = b["r"]
            sel = [x for x in rows if x["ball"] == name and x["dist_in"] == b["d"]]
            pa = np.mean([x["best_P"] for x in sel])
            pf = np.mean([x["fixed_P"] for x in sel])
            best_s = f"{r['theta']:4.0f}  {r['rps']:6.1f} ({0.03*r['rps']:3.1f})  {pa:.2f}" if r else "     no shot              "
            fix_s = f"{b['fixed_rps']:6.1f}  {pf:.2f}" if np.isfinite(b["fixed_rps"]) else "    --      "
            print(f" {b['d']:4.0f} | {best_s} |   {fix_s}    | {b["phi"]} deg")
        print(f" fixed {t['th_fix']:.0f} deg: mean P over listed distances {t['mean_p']:.2f}")

    print("\nP(score) with the distance-only lookup, by approach angle off the opening's facing direction")
    for name in tables:
        for key, label in (("best_P", "best angle"), ("fixed_P", f"fixed {tables[name]['th_fix']:.0f} deg")):
            print(f"\n {name} {label}:  dist " + "  ".join(f"{p:>5.0f}deg" for p in APPROACH_DEG))
            for b in tables[name]["best"]:
                vals = []
                for phi in APPROACH_DEG:
                    r = [x for x in rows if x["ball"] == name and x["dist_in"] == b["d"] and x["approach_deg"] == phi]
                    vals.append(f"{r[0][key]:8.2f}" if r else "     ---")
                print(f"                {b['d']:4.0f}  " + " ".join(vals))
    plot(rows, tables, out)


def plot(rows, tables, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5))
    colors = {"POLLEN": "#d4a017", "NECTAR": "#c0392b"}
    for name, t in tables.items():
        ok = [b for b in t["best"] if b["r"]]
        d = [b["d"] for b in ok]
        axs[0, 0].plot(d, [b["r"]["theta"] for b in ok], "o-", color=colors[name], label=name)
        rps = np.array([b["r"]["rps"] for b in ok])
        axs[0, 1].errorbar(d, rps, yerr=0.03 * rps, fmt="o-", ms=3, capsize=2, color=colors[name], label=f"{name} best angle")
        axs[0, 1].plot([b["d"] for b in t["best"]], [b["fixed_rps"] for b in t["best"]], "s--", ms=3,
                       color=colors[name], alpha=0.6, label=f"{name} fixed {t['th_fix']:.0f} deg")
    axs[0, 0].set_ylabel("best hood angle (deg)"); axs[0, 1].set_ylabel("flywheel RPS (bars = 1 sigma)")
    axs[0, 2].axis("off")
    for j, name in enumerate(tables):
        ax = axs[1, j]
        for phi in APPROACH_DEG:
            r = sorted([x for x in rows if x["ball"] == name and x["approach_deg"] == phi], key=lambda x: x["dist_in"])
            if r:
                ax.plot([x["dist_in"] for x in r], [x["best_P"] for x in r], "o-", ms=3, label=f"{phi:.0f} deg off-axis")
        ax.set_title(f"{name}, best angle: distance-only lookup"); ax.set_ylim(0, 1.02); ax.set_ylabel("P(score)")
        ax.legend(fontsize=8)
    ax = axs[1, 2]
    for name, t in tables.items():
        for phi, ls in ((0.0, "-"), (40.0, "--")):
            r = sorted([x for x in rows if x["ball"] == name and x["approach_deg"] == phi], key=lambda x: x["dist_in"])
            ax.plot([x["dist_in"] for x in r], [x["fixed_P"] for x in r], ls, color=colors[name],
                    label=f"{name} fixed {t['th_fix']:.0f} deg, {phi:.0f} deg off-axis")
    ax.set_title("fixed hood: distance-only lookup"); ax.set_ylim(0, 1.02); ax.legend(fontsize=7)
    for ax in axs.ravel():
        ax.grid(alpha=0.3); ax.set_xlabel("horizontal distance shooter -> floor aim point (in)")
    axs[0, 0].legend(); axs[0, 1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "6_lookup_table.png"), dpi=130)
    print(f"\nWrote {out}/lookup_table.csv and {out}/6_lookup_table.png")


