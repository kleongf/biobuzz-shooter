"""`biobuzz` command line."""

from __future__ import annotations

import argparse
import math
import sys

from . import table as tbl

BALLS = ("pollen", "nectar")


def _where(args):
    return dict(alliance=args.alliance, facing=args.facing)


def cmd_aim_point(args):
    x, y, z = tbl.floor_aim_point(**_where(args))
    print(f"{args.alliance} HIVE, raised CELL facing {args.facing} wall")
    print(f"floor aim point: x = {x:+.2f} in, y = {y:+.2f} in   (aim height {z:.1f} in above the TILES)")


def cmd_shot(args):
    if args.at is not None:
        dist = tbl.distance_to_aim(tuple(args.at), **_where(args))
        print(f"shooter at ({args.at[0]:+.1f}, {args.at[1]:+.1f}) in -> {dist:.1f} in to the floor aim point")
    else:
        dist = args.distance
    t = tbl.load(args.table)
    balls = [args.ball] if args.ball else list(BALLS)
    for ball in balls:
        try:
            s = t[ball].shot(dist, fixed_hood=args.fixed_hood)
        except ValueError as e:
            print(f"{ball.upper():6s} {e}")
            continue
        print(f"{ball.upper():6s} hood {s.hood_deg:4.1f} deg   {s.rps:5.1f} RPS (1 sigma {s.sigma_rps:.1f})   "
              f"expected P(score) {s.p_score:.2f}")


def cmd_table(args):
    t = tbl.load(args.table)
    for ball in [args.ball] if args.ball else list(BALLS):
        b = t[ball]
        print(f"\n{ball.upper()}  (distance = horizontal, shooter -> floor aim point)")
        print(f" dist |  best hood   RPS  (sigma)   P  |  fixed {b.fixed_hood_deg:.0f} deg: RPS    P")
        for i, d in enumerate(b.dist_in):
            fixed = (f"{b.fixed_rps[i]:5.1f}  {b.fixed_p[i]:.2f}" if math.isfinite(b.fixed_rps[i])
                     else "  can't reach")
            print(f" {d:4.0f} |   {b.hood_deg[i]:4.0f}    {b.rps[i]:5.1f} ({0.03 * b.rps[i]:.1f})  {b.p_score[i]:.2f} |"
                  f"            {fixed}")


def cmd_optimise(args):
    from . import sim
    sim.run(args.quick, args.out)


def cmd_build_table(args):
    from . import lookup
    lookup.main(args.quick, args.out)


def cmd_aim_test(args):
    from . import aimtest
    aimtest.main(args.quick, args.out)


def build_parser():
    p = argparse.ArgumentParser(prog="biobuzz", description="BIOBUZZ dual-flywheel shooter: lookup and simulation.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def where(sp):
        sp.add_argument("--alliance", choices=tuple(tbl.ALLIANCE_X_IN), default="red")
        sp.add_argument("--facing", choices=tuple(tbl.FACING_SIGN), default="rear",
                        help="wall the raised CELL opens toward")

    sp = sub.add_parser("aim-point", help="floor point to aim the turret at")
    where(sp)
    sp.set_defaults(func=cmd_aim_point)

    sp = sub.add_parser("shot", help="hood angle and flywheel RPS for a distance or field position")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--distance", type=float, help="inches, shooter to the floor aim point")
    g.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), help="shooter field position, inches")
    sp.add_argument("--ball", choices=BALLS, help="default: both")
    sp.add_argument("--fixed-hood", action="store_true", help="use the fixed-hood column")
    sp.add_argument("--table", help="CSV from build-table (default: the bundled table)")
    where(sp)
    sp.set_defaults(func=cmd_shot)

    sp = sub.add_parser("table", help="print the lookup table")
    sp.add_argument("--ball", choices=BALLS)
    sp.add_argument("--table")
    sp.set_defaults(func=cmd_table)

    for name, func, out, hlp in (
            ("optimise", cmd_optimise, "output_optimise", "per-position optimiser and plots (slow)"),
            ("build-table", cmd_build_table, "output_lookup", "rebuild the distance lookup table (slow)"),
            ("aim-test", cmd_aim_test, "output_aim", "does the best aim point depend on approach angle (slow)")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--quick", action="store_true", help="coarse grid, a few minutes")
        sp.add_argument("--out", default=out)
        sp.set_defaults(func=func)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
