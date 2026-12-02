"""
BioBuzz (FTC 2026-27) dual-flywheel shooter Monte Carlo simulation.

Finds, for POLLEN and NECTAR launched into the upward-facing CELL of your HIVE:
  * the best point in the CELL opening to aim for,
  * the best launch (hood) angle,
  * the flywheel speed in revolutions per second (RPS),
under noise in robot pose (x, y, heading) and flywheel speed.

Physics: gravity, quadratic drag, Magnus lift from any spin (with spin decay),
a closed CELL (the only way in is through the pentagon opening; the top of the
HIVE is solid, so a ball that crosses the opening plane outside the pentagon is
a miss), and a simple rigid-wall bounce model inside the CELL so shots that
rattle back out of the opening do not count.

Coordinates (inches in config, SI internally):
  origin = field centre on the TILES, z up,
  x = along the HIVE pivot axis (red HIVE at x = -12.75 in, blue at +12.75 in),
  y = horizontal, from the pivot toward the side your up-facing CELL opens to.
  The robot shoots from +y toward -y. The other HIVE state is the mirror image.

Geometry source: BIOBUZZ Competition Manual TU11, sections 9.6 and 9.8
(pivot 43.95 in; HIVE tilted 30 deg; CELL opening is a 20 in x 14 in pentagon
with 7.61 in vertical sides, 12.04 in deep; opening bottom lip 53.5 in and
top 65.6 in above the TILES; HIVE is 42.91 in end to end).

Run:  biobuzz optimise [--quick] [--out DIR]
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np

IN = 0.0254  # metres per inch
DIRECT_MAX_DEG = 66.0  # "direct" shots (short flight time) vs lobs
MAX_APEX_IN = 90.0     # reject nominal shots that peak higher than this (practicality)
G = np.array([0.0, 0.0, -9.81])


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class Ball:
    name: str
    diameter_in: float
    mass_g: float

    @property
    def r(self) -> float:
        return self.diameter_in * IN / 2

    @property
    def m(self) -> float:
        return self.mass_g / 1000.0


# Masses per the BIOBUZZ game manual: POLLEN 0.055 lb, NECTAR 0.091 lb.
POLLEN = Ball("POLLEN", 2.8, 24.9)
NECTAR = Ball("NECTAR", 3.6, 41.3)


@dataclass
class Shooter:
    wheel_diameter_mm: float = 72.0
    launch_height_in: float = 17.0
    # Dual-wheel shooter (a wheel on each side of the ball, same RPS): with no slip
    # the ball leaves at the wheel surface speed. `efficiency` folds in slip and
    # compression. Calibrate it: measure exit speed (high-speed video) at a known RPS.
    efficiency: float = 0.85
    # Spin ratio S = r*omega/v at exit. Equal wheel speeds -> S = 0 (no Magnus).
    # If you run the wheels at different speeds, S ~ (v_fast - v_slow)/(v_fast + v_slow).
    spin_ratio: float = 0.0
    backspin: bool = True  # if spin_ratio > 0: True = backspin (lift), False = topspin
    max_rps: float = 150.0

    def exit_speed(self, rps):
        return self.efficiency * np.pi * self.wheel_diameter_mm / 1000.0 * rps


@dataclass
class Aero:
    rho: float = 1.2           # kg/m^3
    cd0: float = 0.50          # smooth sphere, Re ~ 3e4..6e4
    cd_spin: float = 0.10      # extra drag per unit spin ratio
    spin_decay_tau_s: float = 1.0


@dataclass
class Noise:
    pos_sigma_in: float = 1.0        # robot x and y, each axis
    heading_sigma_deg: float = 1.0   # turret / drivetrain heading error
    rps_sigma_frac: float = 0.03     # flywheel speed, 1 sigma, fraction of setpoint


@dataclass
class CellContact:
    restitution: float = 0.5     # hollow PE ball on polycarbonate panel
    tangential_keep: float = 0.85
    settle_time_s: float = 1.2


@dataclass
class Hive:
    alliance_x_in: float = -12.75     # red HIVE; blue is +12.75
    pivot_z_in: float = 43.95
    tilt_deg: float = 30.0
    half_length_in: float = 42.91 / 2  # pivot -> outer face of CELL
    opening_bottom_z_in: float = 53.5
    cell_depth_in: float = 12.04
    # Opening pentagon in (u, w) inches: u along pivot axis, w up the opening face.
    pentagon_in: tuple = ((-10.0, 0.0), (10.0, 0.0), (10.0, 7.61), (0.0, 14.0), (-10.0, 7.61))
    # Turret yaw target: the robot points its shot at hive.point(0, aim_w_in).
    # Its floor projection is the reference point for distance lookups.
    aim_w_in: float = 6.7   # where the optimiser's best shots cross (~59.3 in up)

    def __post_init__(self):
        t = np.radians(self.tilt_deg)
        self.n = np.array([0.0, np.cos(t), np.sin(t)])     # opening normal, outward
        self.u = np.array([1.0, 0.0, 0.0])
        self.w = np.array([0.0, -np.sin(t), np.cos(t)])    # up the opening face
        pivot = np.array([self.alliance_x_in, 0.0, self.pivot_z_in]) * IN
        dz = self.opening_bottom_z_in * IN - pivot[2]
        y0 = (self.half_length_in * IN - np.sin(t) * dz) / np.cos(t)
        self.P0 = np.array([self.alliance_x_in * IN, y0, self.opening_bottom_z_in * IN])
        self.pivot = pivot
        poly = np.array(self.pentagon_in) * IN
        self.poly = poly
        a, b = poly, np.roll(poly, -1, axis=0)
        e = b - a
        nin = np.stack([-e[:, 1], e[:, 0]], axis=1)
        nin /= np.linalg.norm(nin, axis=1, keepdims=True)
        self.edge_a, self.edge_n = a, nin  # CCW polygon -> left normal points inward

    def point(self, u_in, w_in):
        return self.P0 + self.u * u_in * IN + self.w * w_in * IN

    def edge_clearance(self, a, b):
        """Min signed distance (m) from points (a,b) in the opening plane to the
        pentagon edges; positive inside."""
        d = (a[:, None] - self.edge_a[None, :, 0]) * self.edge_n[None, :, 0] + \
            (b[:, None] - self.edge_a[None, :, 1]) * self.edge_n[None, :, 1]
        return d.min(axis=1)


# --------------------------------------------------------------------------
# Flight
# --------------------------------------------------------------------------

def _accel(v, t, axis, omega0, ball: Ball, aero: Aero):
    speed = np.linalg.norm(v, axis=1, keepdims=True)
    omega = omega0[:, None] * np.exp(-t / aero.spin_decay_tau_s)
    S = ball.r * omega / speed
    cl = S / (2.022 * S + 0.981)
    cd = aero.cd0 + aero.cd_spin * S
    k = 0.5 * aero.rho * np.pi * ball.r ** 2 / ball.m
    vhat = v / speed
    return G - k * cd * speed * v + k * cl * speed ** 2 * np.cross(axis, vhat)


def launch_state(robot_xy, yaw, theta, rps, ball, sh: Shooter):
    """robot_xy (N,2) m, yaw (N,) rad (heading of shot in xy plane), theta (N,) rad."""
    n = len(yaw)
    p0 = np.column_stack([robot_xy, np.full(n, sh.launch_height_in * IN)])
    v = sh.exit_speed(rps)
    d = np.column_stack([np.cos(theta) * np.cos(yaw), np.cos(theta) * np.sin(yaw), np.sin(theta)])
    v0 = d * v[:, None]
    axis = np.cross(d, np.array([0.0, 0.0, 1.0]))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    if not sh.backspin:
        axis = -axis
    omega0 = sh.spin_ratio * v / ball.r
    return p0, v0, axis, omega0


def fly(p0, v0, axis, omega0, ball, aero, hive: Hive, dt=0.003, tmax=2.5):
    """Integrate (RK4) until each ball crosses the CELL opening plane or hits the floor."""
    n = len(p0)
    p, v = p0.copy(), v0.copy()
    done = np.zeros(n, bool)
    crossed = np.zeros(n, bool)
    pc, vc, tc = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    s = (p - hive.P0) @ hive.n
    zmax = p[:, 2].copy()
    t = 0.0
    while t < tmax and not done.all():
        a = np.where(~done)[0]
        pa, va, ax, om = p[a], v[a], axis[a], omega0[a]
        k1v = _accel(va, t, ax, om, ball, aero); k1p = va
        k2v = _accel(va + 0.5 * dt * k1v, t + 0.5 * dt, ax, om, ball, aero); k2p = va + 0.5 * dt * k1v
        k3v = _accel(va + 0.5 * dt * k2v, t + 0.5 * dt, ax, om, ball, aero); k3p = va + 0.5 * dt * k2v
        k4v = _accel(va + dt * k3v, t + dt, ax, om, ball, aero); k4p = va + dt * k3v
        pn = pa + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        vn = va + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        sn = (pn - hive.P0) @ hive.n
        so = s[a]
        cross = (so > 0) & (sn <= 0)
        if cross.any():
            f = (so[cross] / (so[cross] - sn[cross]))[:, None]
            idx = a[cross]
            pc[idx] = pa[cross] + f * (pn[cross] - pa[cross])
            vc[idx] = va[cross] + f * (vn[cross] - va[cross])
            tc[idx] = t + f[:, 0] * dt
            crossed[idx] = True
            done[idx] = True
        floor = (pn[:, 2] <= ball.r) & ~cross
        done[a[floor]] = True
        p[a], v[a], s[a] = pn, vn, sn
        zmax[a] = np.maximum(zmax[a], pn[:, 2])
        t += dt
    return crossed, pc, vc, tc, zmax


# --------------------------------------------------------------------------
# Inside the CELL: does it stay in?
# --------------------------------------------------------------------------

def retained(pc, vc, ball, hive: Hive, cc: CellContact, dt=0.0005):
    """Bounce the ball around the CELL (pentagonal prism, rigid walls, gravity
    only) and return True for balls that do not come back out of the opening."""
    n = len(pc)
    if n == 0:
        return np.zeros(0, bool)
    R = np.stack([hive.u, hive.w, -hive.n])         # world -> (a, b, depth)
    q = (pc - hive.P0) @ R.T
    v = vc @ R.T
    g = R @ G
    D = hive.cell_depth_in * IN
    r = ball.r
    out = np.zeros(n, bool)
    e, kt = cc.restitution, cc.tangential_keep

    walls_n = [np.array([nx, ny, 0.0]) for nx, ny in hive.edge_n] + [np.array([0.0, 0.0, -1.0])]
    walls_p = [np.array([ax, ay, 0.0]) for ax, ay in hive.edge_a] + [np.array([0.0, 0.0, D])]

    for _ in range(int(cc.settle_time_s / dt)):
        v = v + g * dt
        q = q + v * dt
        inside = q[:, 2] > 0
        for wn, wp in zip(walls_n, walls_p):
            dist = (q - wp) @ wn
            vn = v @ wn
            hit = inside & (dist < r) & (vn < 0)
            if hit.any():
                vt = v[hit] - vn[hit, None] * wn
                v[hit] = kt * vt - e * vn[hit, None] * wn
                q[hit] += (r - dist[hit])[:, None] * wn
        out |= q[:, 2] < -r
        if out.all():
            break
    return ~out


# --------------------------------------------------------------------------
# Monte Carlo evaluation
# --------------------------------------------------------------------------

@dataclass
class World:
    ball: Ball
    shooter: Shooter = field(default_factory=Shooter)
    aero: Aero = field(default_factory=Aero)
    noise: Noise = field(default_factory=Noise)
    hive: Hive = field(default_factory=Hive)
    cell: CellContact = field(default_factory=CellContact)


def aim_yaw(robot_xy, target):
    return np.arctan2(target[1] - robot_xy[:, 1], target[0] - robot_xy[:, 0])


def nominal_crossing(world: World, robot_xy_in, thetas_deg, rps, aim_u_in=0.0):
    """Noise-free shots. Returns (crossed, u_in, w_in, clearance_in, t, entry speed)."""
    W = world
    robot = np.atleast_2d(np.asarray(robot_xy_in, float)) * IN
    robot = np.broadcast_to(robot, (len(rps), 2)).copy()
    tgt = W.hive.point(aim_u_in, W.hive.aim_w_in)
    yaw = aim_yaw(robot, tgt)
    p0, v0, ax, om = launch_state(robot, yaw, np.radians(thetas_deg), rps, W.ball, W.shooter)
    crossed, pc, vc, tc, zmax = fly(p0, v0, ax, om, W.ball, W.aero, W.hive)
    rel = pc - W.hive.P0
    a, b = rel @ W.hive.u, rel @ W.hive.w
    clr = W.hive.edge_clearance(a, b)
    return crossed, a / IN, b / IN, clr / IN, tc, np.linalg.norm(vc, axis=1), zmax / IN


def monte_carlo(world: World, robot_xy_in, thetas_deg, rps, z, aim_u_in=0.0):
    """Each row of (thetas_deg, rps) is a candidate; z is (N,4) standard normals
    shared by every candidate (common random numbers). Returns P(score) per
    candidate plus the per-shot results for the first candidate."""
    W, nz = world, world.noise
    K, N = len(rps), len(z)
    th = np.repeat(np.radians(thetas_deg), N)
    rp = np.repeat(rps, N)
    zz = np.tile(z, (K, 1))
    nominal = np.asarray(robot_xy_in, float) * IN
    true_xy = nominal + zz[:, :2] * nz.pos_sigma_in * IN
    # The robot believes it is at `nominal`, so it aims from there...
    tgt = W.hive.point(aim_u_in, W.hive.aim_w_in)
    yaw = np.arctan2(tgt[1] - nominal[1], tgt[0] - nominal[0]) + np.radians(nz.heading_sigma_deg) * zz[:, 2]
    rp_true = rp * (1.0 + nz.rps_sigma_frac * zz[:, 3])
    # ...but launches from where it really is.
    p0, v0, ax, om = launch_state(true_xy, yaw, th, rp_true, W.ball, W.shooter)
    crossed, pc, vc, tc, _ = fly(p0, v0, ax, om, W.ball, W.aero, W.hive)
    rel = pc - W.hive.P0
    a, b = rel @ W.hive.u, rel @ W.hive.w
    entered = crossed & (W.hive.edge_clearance(a, b) >= W.ball.r)
    score = np.zeros_like(entered)
    idx = np.where(entered)[0]
    score[idx] = retained(pc[idx], vc[idx], W.ball, W.hive, W.cell)
    P = score.reshape(K, N).mean(axis=1)
    Pin = entered.reshape(K, N).mean(axis=1)
    shots = dict(a=a / IN, b=b / IN, crossed=crossed, entered=entered, score=score)
    return P, Pin, shots


def smooth(x, k=3):
    if len(x) < k:
        return x
    pad = np.pad(x, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def optimise_at(world: World, robot_xy_in, thetas, rps_scan, n_mc, n_rps, z):
    """For one robot position: for every launch angle, pick the RPS window where the
    noise-free shot enters the opening, Monte Carlo it, keep the best."""
    T, Rr = np.meshgrid(thetas, rps_scan, indexing="ij")
    crossed, u, w, clr, tc, vin, apex = nominal_crossing(world, robot_xy_in, T.ravel(), Rr.ravel())
    ok = (crossed & (clr >= 0) & (apex <= MAX_APEX_IN)).reshape(T.shape)
    apex = apex.reshape(T.shape)
    w = w.reshape(T.shape)
    cand_t, cand_r = [], []
    for i, th in enumerate(thetas):
        good = np.where(ok[i])[0]
        if len(good) == 0:
            continue
        lo, hi = rps_scan[good.min()], rps_scan[good.max()]
        span = hi - lo
        rr = np.linspace(lo - 0.15 * span, hi + 0.15 * span, n_rps)
        # keep the window under the apex cap (apex rises with RPS at fixed angle)
        cap = rps_scan[apex[i] <= MAX_APEX_IN]
        rr = rr[rr <= (cap.max() if len(cap) else 0)]
        if len(rr) < 3:
            continue
        cand_t.append(np.full(len(rr), th))
        cand_r.append(rr)
    if not cand_t:
        return None
    ct, cr = np.concatenate(cand_t), np.concatenate(cand_r)
    P, Pin, _ = monte_carlo(world, robot_xy_in, ct, cr, z)
    per_theta = {}
    for th in np.unique(ct):
        m = ct == th
        Ps, Pis = smooth(P[m]), smooth(Pin[m])
        j = int(np.argmax(Ps))
        per_theta[float(th)] = (float(cr[m][j]), float(Ps[j]), float(Pis[j]))
    best_th = max(per_theta, key=lambda k: per_theta[k][1])
    rps_best, p_best, pin_best = per_theta[best_th]
    _, ub, wb, _, tb, vb, zb = nominal_crossing(world, robot_xy_in, np.array([best_th]), np.array([rps_best]))
    return dict(theta=best_th, rps=rps_best, P=p_best, P_enter=pin_best, apex_in=float(zb[0]),
                aim_u=float(ub[0]), aim_w=float(wb[0]), tof=float(tb[0]), v_entry=float(vb[0]),
                per_theta=per_theta, cand=(ct, cr, P))


def rps_for_aim(world: World, robot_xy_in, theta_deg, aim_w_in, lo=10.0, hi=None, iters=22):
    """Bisection on RPS so the noise-free shot crosses the opening plane at height
    aim_w (vectorised over robot positions)."""
    hi = hi or world.shooter.max_rps
    robot = np.atleast_2d(robot_xy_in)
    n = len(robot)
    aim_w_in = np.broadcast_to(aim_w_in, (n,))
    lo_v, hi_v = np.full(n, lo), np.full(n, hi)
    W = world
    for _ in range(iters):
        mid = 0.5 * (lo_v + hi_v)
        tgt = W.hive.point(0.0, W.hive.aim_w_in)
        xy = robot * IN
        yaw = aim_yaw(xy, tgt)
        p0, v0, ax, om = launch_state(xy, yaw, np.full(n, np.radians(theta_deg)), mid, W.ball, W.shooter)
        crossed, pc, vc, tc, _ = fly(p0, v0, ax, om, W.ball, W.aero, W.hive)
        wv = ((pc - W.hive.P0) @ W.hive.w) / IN
        too_low = ~crossed | (wv < aim_w_in)
        lo_v = np.where(too_low, mid, lo_v)
        hi_v = np.where(too_low, hi_v, mid)
    return 0.5 * (lo_v + hi_v)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(quick: bool, outdir: str, seed: int = 7):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    hive = Hive()
    top = hive.point(0, 14.0) / IN
    print(f"Geometry check: opening bottom lip y={hive.P0[1]/IN:.2f} in, z={hive.P0[2]/IN:.2f} in; "
          f"apex y={top[1]:.2f} in, z={top[2]:.2f} in (manual: 53.5 / 65.6 in)")

    if quick:
        ys = np.arange(30, 65, 8.0)
        thetas = np.arange(30, 86, 3.0)
        n_mc, n_rps = 150, 12
        rps_scan = np.arange(20, 150, 1.0)
    else:
        ys = np.arange(28, 65, 4.0)
        thetas = np.arange(26, 86, 2.0)
        n_mc, n_rps = 300, 16
        rps_scan = np.arange(20, 150, 0.5)

    results = {}
    for ball in (POLLEN, NECTAR):
        W = World(ball=ball, hive=hive)
        z = rng.standard_normal((n_mc, 4))
        rows = []
        print(f"\n=== {ball.name}  d={ball.diameter_in} in  m={ball.mass_g} g ===")
        print(" robot_y  dist_to_lip | best_angle  RPS  (sigma RPS) | aim w (height) | P(score) P(enter) | tof  v_in  apex")
        for y in ys:
            robot = np.array([hive.alliance_x_in, y])
            r = optimise_at(W, robot, thetas, rps_scan, n_mc, n_rps, z)
            if r is None:
                print(f"  {y:5.1f}  no feasible shot")
                continue
            r["robot_y"] = float(y)
            r["dist_to_lip"] = float(y - hive.P0[1] / IN)
            aim_h = (hive.point(0, r["aim_w"]) / IN)[2]
            r["aim_height"] = float(aim_h)
            rows.append(r)
            print(f"  {y:5.1f}  {r['dist_to_lip']:6.1f} in  |  {r['theta']:5.1f} deg {r['rps']:6.1f} "
                  f"(+/-{0.03*r['rps']:4.1f}) | w={r['aim_w']:5.2f} in ({aim_h:5.1f} in) | "
                  f"{r['P']:.2f}    {r['P_enter']:.2f}   | {r['tof']:.2f}s {r['v_entry']:.1f} m/s {r['apex_in']:.0f} in")
        results[ball.name] = dict(world=W, rows=rows, z=z)

    # Fixed hood angle: best average P(score) over all shooting positions.
    summary = {}
    for name, res in results.items():
        rows = res["rows"]
        allth = sorted(set.union(*[set(r["per_theta"]) for r in rows]))
        get = lambda r, th: r["per_theta"].get(th, (np.nan, 0.0, 0.0))
        mean_p = {th: np.mean([get(r, th)[1] for r in rows]) for th in allth}
        th_fix = max(mean_p, key=mean_p.get)
        table = [(r["robot_y"], r["dist_to_lip"], *get(r, th_fix)) for r in rows]
        res["fixed"] = dict(theta=th_fix, mean_P=mean_p, table=table)
        direct = {th: p for th, p in mean_p.items() if th <= DIRECT_MAX_DEG}
        th_dir = max(direct, key=direct.get)
        res["fixed"]["direct_theta"] = th_dir
        res["fixed"]["direct_table"] = [(r["robot_y"], r["dist_to_lip"], *get(r, th_dir)) for r in rows]
        print(f"\n{name}: best fixed DIRECT-shot angle (<= {DIRECT_MAX_DEG} deg) {th_dir:.0f} deg, mean P(score) {mean_p[th_dir]:.2f}")
        for y, d, rps, p, pin in res["fixed"]["direct_table"]:
            print(f"   {y:5.1f}  {rps:6.1f}   {0.03*rps:4.1f}     {p:.2f}")
        print(f"\n{name}: best FIXED hood angle {th_fix:.0f} deg, mean P(score) {mean_p[th_fix]:.2f} over y={rows[0]['robot_y']:.0f}..{rows[-1]['robot_y']:.0f} in")
        print("   robot_y  RPS   sigma_RPS  P(score)")
        for y, d, rps, p, pin in table:
            print(f"   {y:5.1f}  {rps:6.1f}   {0.03*rps:4.1f}     {p:.2f}")
        summary[name] = dict(direct_angle_deg=th_dir, direct_angle_mean_P=float(mean_p[th_dir]),
                             direct_lookup=[dict(robot_y_in=y, rps=rps, sigma_rps=0.03 * rps, P=p)
                                            for y, d, rps, p, pin in res["fixed"]["direct_table"]],
                             fixed_angle_deg=th_fix,
                             fixed_angle_mean_P=float(mean_p[th_fix]),
                             lookup=[dict(robot_y_in=y, dist_to_lip_in=d, rps=rps, sigma_rps=0.03 * rps, P=p)
                                     for y, d, rps, p, pin in table],
                             per_position_best=[{k: v for k, v in r.items() if k not in ("per_theta", "cand")}
                                                for r in rows])

    # One hood angle for both balls (single fixed hood).
    pa, na = results["POLLEN"]["fixed"]["mean_P"], results["NECTAR"]["fixed"]["mean_P"]
    both = {th: 0.5 * (pa[th] + na[th]) for th in set(pa) & set(na)}
    th_both = max(both, key=both.get)
    print(f"\nShared hood angle for both balls: {th_both:.0f} deg "
          f"(POLLEN mean P {pa[th_both]:.2f}, NECTAR mean P {na[th_both]:.2f})")
    summary["shared_angle_deg"] = th_both
    summary["shared_angle_P"] = dict(POLLEN=float(pa[th_both]), NECTAR=float(na[th_both]))
    summary["assumptions"] = dict(pollen=asdict(POLLEN), nectar=asdict(NECTAR), shooter=asdict(Shooter()),
                                  aero=asdict(Aero()), noise=asdict(Noise()), cell=asdict(CellContact()))
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    plots(results, hive, outdir, quick, rng, th_both)
    return results, summary


def plots(results, hive, outdir, quick, rng, th_both):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    colors = {"POLLEN": "#d4a017", "NECTAR": "#c0392b"}

    # 1. Side view with best trajectories
    fig, ax = plt.subplots(figsize=(11, 6))
    cell_poly = []
    for (u, w) in [(0, 0), (0, 7.61), (0, 14.0)]:
        cell_poly.append(hive.point(u, w) / IN)
    D = hive.cell_depth_in
    face = np.array([hive.point(0, 0), hive.point(0, 14.0)]) / IN
    back = face - hive.n * D
    outline = np.array([face[0], face[1], back[1], back[0], face[0]])
    ax.fill(outline[:, 1], outline[:, 2], color="#ddd", ec="k", lw=1, label="CELL (side section)")
    ax.plot(face[:, 1], face[:, 2], "g-", lw=4, label="opening")
    ax.plot([0, hive.P0[1] / IN], [hive.pivot_z_in, hive.P0[2] / IN], "k--", lw=1)
    ax.plot([-19.5, 0, 19.5], [0, hive.pivot_z_in, 0], color="gray", lw=2, label="frame")
    for name, res in results.items():
        W = res["world"]
        for r in res["rows"][:: max(1, len(res["rows"]) // 4)]:
            robot = np.array([[hive.alliance_x_in, r["robot_y"]]]) * IN
            yaw = aim_yaw(robot, hive.point(0, hive.aim_w_in))
            p0, v0, axv, om = launch_state(robot, yaw, np.radians([r["theta"]]), np.array([r["rps"]]), W.ball, W.shooter)
            p, v, pts, t = p0.copy(), v0.copy(), [p0[0].copy()], 0.0
            while t < 2 and (p[0] - hive.P0) @ hive.n > -D * IN * 0.3 and p[0, 2] > 0:
                a = _accel(v, t, axv, om, W.ball, W.aero)
                v = v + a * 0.002; p = p + v * 0.002; t += 0.002
                pts.append(p[0].copy())
            pts = np.array(pts) / IN
            ax.plot(pts[:, 1], pts[:, 2], color=colors[name], lw=1.5, alpha=0.9)
        ax.plot([], [], color=colors[name], label=f"{name} best shots")
    ax.set_xlim(-5, 68); ax.set_ylim(0, 80); ax.set_aspect("equal")
    ax.set_xlabel("y: distance from HIVE pivot plane (in)"); ax.set_ylabel("height above TILES (in)")
    ax.set_title("Best shot per robot position (side view, x = HIVE centre)")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "1_side_view.png"), dpi=130); plt.close(fig)

    # 2. P(score) landscape at mid-range position
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, res) in zip(axs, results.items()):
        rows = res["rows"]
        r = rows[len(rows) // 2]
        ct, cr, P = r["cand"]
        sc = ax.scatter(ct, cr, c=P, cmap="viridis", s=14, vmin=0, vmax=1)
        ax.plot(r["theta"], r["rps"], "r*", ms=15)
        fig.colorbar(sc, ax=ax, label="P(score)")
        ax.set_xlabel("launch angle (deg)"); ax.set_ylabel("flywheel RPS")
        ax.set_title(f"{name}: robot at y={r['robot_y']:.0f} in -> best {r['theta']:.0f} deg @ {r['rps']:.1f} RPS")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "2_angle_rps_landscape.png"), dpi=130); plt.close(fig)

    # 3. Fixed-angle performance and RPS lookup
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, res in results.items():
        mp = res["fixed"]["mean_P"]
        ths = sorted(mp)
        axs[0].plot(ths, [mp[t] for t in ths], color=colors[name], label=name)
        tab = np.array(res["fixed"]["table"])
        axs[1].errorbar(tab[:, 0], tab[:, 2], yerr=0.03 * tab[:, 2], color=colors[name], capsize=3,
                        label=f"{name} @ {res['fixed']['theta']:.0f} deg (bars = 1 sigma)")
        dt_ = np.array(res["fixed"]["direct_table"])
        axs[1].plot(dt_[:, 0], dt_[:, 2], "s--", color=colors[name], alpha=0.7,
                    label=f"{name} direct @ {res['fixed']['direct_theta']:.0f} deg")
        axs[2].plot(dt_[:, 0], dt_[:, 3], "s:", color=colors[name], alpha=0.7,
                    label=f"{name} direct {res['fixed']['direct_theta']:.0f} deg")
        axs[2].plot(tab[:, 0], tab[:, 3], "o-", color=colors[name], label=f"{name} fixed {res['fixed']['theta']:.0f} deg")
        rows = res["rows"]
        axs[2].plot([r["robot_y"] for r in rows], [r["P"] for r in rows], "--", color=colors[name], alpha=0.6,
                    label=f"{name} best angle per spot")
    axs[0].axvline(th_both, color="k", ls=":", label=f"shared {th_both:.0f} deg")
    axs[0].set_xlabel("fixed hood angle (deg)"); axs[0].set_ylabel("mean P(score) over positions"); axs[0].legend(fontsize=8)
    axs[1].set_xlabel("robot y (in from field centre line)"); axs[1].set_ylabel("flywheel RPS"); axs[1].legend(fontsize=8)
    axs[2].set_xlabel("robot y (in)"); axs[2].set_ylabel("P(score)"); axs[2].set_ylim(0, 1.02); axs[2].legend(fontsize=7)
    for a in axs: a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "3_fixed_angle_and_rps_table.png"), dpi=130); plt.close(fig)

    # 4. Impact scatter on the opening at the mid-range best shot
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (name, res) in zip(axs, results.items()):
        W, rows = res["world"], res["rows"]
        r = rows[len(rows) // 2]
        z = rng.standard_normal((1500, 4))
        P, Pin, s = monte_carlo(W, np.array([hive.alliance_x_in, r["robot_y"]]),
                                np.array([r["theta"]]), np.array([r["rps"]]), z)
        ax.add_patch(Polygon(np.array(hive.pentagon_in), closed=True, fill=False, lw=2))
        m = s["crossed"]
        cls = np.where(s["score"], 0, np.where(s["entered"], 1, 2))[m]
        for k, (lab, c) in enumerate([("scored", "tab:green"), ("entered, bounced out", "tab:orange"), ("missed", "tab:red")]):
            ax.scatter(s["a"][m][cls == k], s["b"][m][cls == k], s=5, c=c, label=lab, alpha=0.6)
        ax.plot(r["aim_u"], r["aim_w"], "k+", ms=18, mew=2, label="aim point")
        ax.set_xlim(-16, 16); ax.set_ylim(-6, 20); ax.set_aspect("equal")
        ax.set_xlabel("u: across opening (in)"); ax.set_ylabel("w: up the opening face (in)")
        ax.set_title(f"{name}, y={r['robot_y']:.0f} in, {r['theta']:.0f} deg, {r['rps']:.1f} RPS: P={P[0]:.2f}")
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "4_impact_scatter.png"), dpi=130); plt.close(fig)

    # 5. Field heatmap at the shared hood angle
    xs = np.arange(-60, 61, 12.0 if quick else 6.0)
    ys = np.arange(28, 65, 6.0 if quick else 4.0)
    X, Y = np.meshgrid(xs, ys)
    pos = np.column_stack([X.ravel(), Y.ravel()])
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, (name, res) in zip(axs, results.items()):
        W, rows = res["world"], res["rows"]
        tab = np.array(res["fixed"]["table"])
        # aim height: interpolate the best aim w vs distance
        aim_w = np.interp(np.hypot(pos[:, 0] - hive.alliance_x_in, pos[:, 1]),
                          [r["robot_y"] for r in rows], [r["aim_w"] for r in rows])
        rps = rps_for_aim(W, pos, th_both, aim_w)
        n = 120 if quick else 250
        z = rng.standard_normal((n, 4))
        Pm = np.zeros(len(pos))
        for i, p in enumerate(pos):
            Pm[i] = monte_carlo(W, p, np.array([th_both]), np.array([rps[i]]), z)[0][0]
        im = ax.pcolormesh(X, Y, Pm.reshape(X.shape), cmap="viridis", vmin=0, vmax=1, shading="nearest")
        fig.colorbar(im, ax=ax, label="P(score)")
        ax.add_patch(plt.Rectangle((hive.alliance_x_in - 10, 12), 20, 7.3, fc="none", ec="w", lw=2))
        ax.add_patch(plt.Rectangle((-24.7, -19.5), 49.4, 39, fc="none", ec="gray", lw=1, ls="--"))
        ax.set_xlim(-72, 72); ax.set_ylim(-22, 72); ax.set_aspect("equal")
        ax.set_title(f"{name}: P(score) from each robot spot, hood {th_both:.0f} deg, RPS per spot")
        ax.set_xlabel("x (in)"); ax.set_ylabel("y (in)")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "5_field_heatmap.png"), dpi=130); plt.close(fig)
    print(f"\nPlots written to {outdir}/")


