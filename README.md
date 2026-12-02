# biobuzz-shooter

Physics simulation and distance lookup table for a dual-flywheel shooter in the
FIRST Tech Challenge 2026-27 game, BIOBUZZ. It answers one question for the
robot code: from this distance, what hood angle and flywheel RPS put POLLEN or
NECTAR into the raised CELL of the HIVE most often?

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

This puts a `biobuzz` command in `.venv/bin`.

## Use

Find the floor point to aim the turret at:

```bash
biobuzz aim-point --alliance red --facing rear
```

`--facing` is the wall the raised CELL opens toward (`rear` or `audience`).
The aim point is centred across the CELL opening, 6.7 in up its face (59.3 in
above the TILES). Projected straight down, it lands 15.9 in from the HIVE
centre line: `(+-12.75, +-15.9)` in, with the origin at the field centre,
+x toward the blue wall and +y away from the audience.

Get a shot from a distance or from the shooter's field position:

```bash
biobuzz shot --distance 36
biobuzz shot --at -12.75 52 --alliance red --facing rear --ball nectar
biobuzz shot --distance 36 --fixed-hood
```

Distance is horizontal, from the shooter's launch point to the floor aim
point. The table covers 14 to 80 in and interpolates linearly between rows.
`--fixed-hood` uses the single hood angle with the best average P(score) over
all distances.

Print the whole table:

```bash
biobuzz table --ball pollen
```

## How the table was built

`biobuzz build-table` simulates each distance from every approach angle that
fits on the field (0, 20, 40, 60 deg off the opening's facing direction). It
picks the hood angle and RPS with the best average P(score) over those
approaches, so the table needs only distance. A table built from head-on shots
alone picks flat, fast shots that drop to about P = 0.2 at 60 deg off-axis.

Model:

- RK4 flight with gravity, quadratic drag, and Magnus lift with spin decay.
  Equal wheel speeds give no spin, so Magnus is zero by default.
- Exit speed = 0.85 x wheel surface speed (72 mm wheels, wheels on both sides
  of the ball). Calibrate `Shooter.efficiency` against high-speed video.
- Ball masses from the game manual: POLLEN 24.9 g, NECTAR 41.3 g.
- Launch height 17 in.
- HIVE geometry from the competition manual: opening bottom lip 53.5 in, top
  65.6 in, pentagon 20 x 14 in on a face tilted 30 deg up, CELL 12.04 in deep.
  The HIVE top is solid, so a ball must cross the pentagon (inset by one ball
  radius) to enter.
- A rigid-wall bounce model inside the CELL rejects balls that rattle back out.
- Noise per shot: robot x and y 1 in (1 sigma each), heading 1 deg, flywheel
  speed 3% of the setpoint. The robot aims from where it thinks it is and
  launches from where it really is.

Change any of these in the dataclasses at the top of `src/biobuzz/sim.py`,
then rebuild:

```bash
biobuzz build-table --out output_lookup
biobuzz shot --distance 36 --table output_lookup/lookup_table.csv
```

Copy the new CSV over `src/biobuzz/data/lookup_table.csv` to make it the
default.

## Other studies

- `biobuzz optimise` finds the best angle and RPS at each robot position
  straight out from the HIVE and writes plots (side view, angle-RPS landscape,
  impact scatter, field heat map).
- `biobuzz aim-test` checks whether the best aim point on the opening moves
  with approach angle.

Each takes `--quick` for a coarse run. Saved results are in `results/`.

### Does the aim point depend on approach angle?

A little, and only from the side. `results/aim_vs_angle.csv` searched aim
points across the opening at 20, 32, 44 and 56 in, from 0 to 60 deg off-axis,
for both balls. It then re-scored the winner and the default centre aim on
2,000 fresh noisy shots.

- Within 15 deg of head-on, the centre aim is best. The search's "winner"
  scores 0 to 2.8 points worse than centre on fresh shots, which sets the
  noise floor of this comparison.
- From 30 deg and wider, at 32 in and beyond, aiming 1 to 3 in toward the
  near side of the opening (the side the robot is on) beat the centre aim in
  all 18 cases, by 1.4 to 4.3 points. The gain is largest around 45 deg.
- The best height does not move with angle. It is 6 in up the face (58.7 in
  above the TILES) almost everywhere, slightly below the 6.7 in default.

Why: the opening face is tilted 30 deg. From the side, a ball that arrives
high crosses the face further back, which is also further across. Speed noise
therefore spreads balls diagonally toward the far side, and the pentagon
narrows toward its top. Aiming toward the near side recentres that spread.

In practice: when the shooter is 30 deg or more off the opening's facing
direction, move the floor aim point about 2 in toward the robot's side along
the HIVE axis (x). The bundled table was built with the centre aim, so its
hood angles and RPS assume the centre.

## Tests

```bash
.venv/bin/pytest
```
