"""Replay a Pilot-3 flight using its logged S1/S4/S2 PWM signals.

The airborne portion is selected by default. The simulated aircraft starts with
the observed attitude, ground speed, and barometric altitude; initial body rates
and vertical velocity are zero.

Usage:
    python3 replay_flight.py pilot3_blackbox_23.csv
    python3 replay_flight.py pilot3_blackbox_23.csv --start 12.0 --duration 8
    python3 replay_flight.py pilot3_blackbox_23.csv --airframe glassbox

Pilot-3 logs are flown on Glass Box; the default airframe is still Foamfly.
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def _airframe_from_argv(argv):
    """--airframe must take effect before SimpleCalculator is imported."""
    for i, arg in enumerate(argv):
        if arg.startswith("--airframe="):
            return arg.split("=", 1)[1]
        if arg == "--airframe" and i + 1 < len(argv):
            return argv[i + 1]
    return None


if __name__ == "__main__" and _airframe_from_argv(sys.argv[1:]):
    os.environ["SIM_AIRFRAME"] = _airframe_from_argv(sys.argv[1:])

import SimpleModel as M  # noqa: E402  (after SIM_AIRFRAME is set)
from SimpleCalculator import AIRFRAME, PRESETS  # noqa: E402

HERE = Path(__file__).resolve().parent
REQUIRED_COLS = (
    "elapsed_s", "ground_speed_mps", "baro_altitude_m", "roll_deg",
    "pitch_deg", "heading_deg", "pwm_s1_us", "pwm_s4_us", "pwm_s2_us",
)


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: no rows")
    missing = [k for k in REQUIRED_COLS if k not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
    return {k: np.array([float(r[k]) for r in rows]) for k in REQUIRED_COLS}


class LoggedPWM:
    """Linearly interpolate the selected log segment on the simulation clock."""

    def __init__(self, t, s1, s4, s2):
        self.t = t - t[0]
        self.channels = (s1, s4, s2)

    def update(self, t):
        return tuple(float(np.interp(t, self.t, values)) for values in self.channels)


def select_window(d, start, duration):
    t = d["elapsed_s"]
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("elapsed_s must contain at least two strictly increasing samples")
    airborne = np.flatnonzero(d["ground_speed_mps"] > 5.0)
    if not len(airborne):
        raise ValueError("log never exceeds 5 m/s ground speed")

    start = float(t[airborne[0]]) if start is None else start
    last_airborne = float(t[airborne[-1]])
    end = last_airborne if duration is None else min(start + duration, last_airborne)
    selected = np.flatnonzero((t >= start) & (t <= end))
    if len(selected) < 2:
        raise ValueError("selected window contains fewer than two log samples")
    return selected


def write_blackbox(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(M.LOG_COLS)
        for row in rows:
            writer.writerow([f"{x:.7f}" if isinstance(x, float) else x for x in row])


def page_spec(path, label):
    # The page parser uses ':' for options; relative paths avoid Windows drive-colon ambiguity.
    relative = os.path.relpath(path.resolve(), HERE)
    return f"{relative}:label={label}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight", type=Path, help="source Pilot-3 blackbox CSV")
    ap.add_argument("--start", type=float, default=None,
                    help="start time in log seconds (default: first sample above 5 m/s)")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds to replay (default: through the last airborne sample)")
    ap.add_argument("--airframe", choices=sorted(PRESETS), default=AIRFRAME,
                    help="airframe preset (default: $SIM_AIRFRAME or foamfly)")
    ap.add_argument("--out", default=None,
                    help="output prefix (default: <flight name>_replay in the current directory)")
    args = ap.parse_args()

    if args.duration is not None and args.duration <= 0:
        ap.error("--duration must be positive")
    if not args.flight.is_file():
        ap.error(f"flight CSV not found: {args.flight}")

    try:
        observed = load_csv(args.flight)
        selected = select_window(observed, args.start, args.duration)
    except ValueError as exc:
        ap.error(str(exc))

    t = observed["elapsed_s"]
    first, last = int(selected[0]), int(selected[-1])
    start = float(t[first])
    total_time = float(t[last] - t[first])
    schedule = LoggedPWM(t[selected], observed["pwm_s1_us"][selected],
                         observed["pwm_s4_us"][selected], observed["pwm_s2_us"][selected])

    print(f"replaying {args.flight} on {AIRFRAME} from {start:.3f} s for {total_time:.3f} s")
    rows = M.simulate(
        1, total_time, pwm_schedule=schedule,
        start_altitude=max(float(observed["baro_altitude_m"][first]), 1.0),
        start_roll_deg=float(observed["roll_deg"][first]),
        start_pitch_deg=float(observed["pitch_deg"][first]),
        start_heading_deg=float(observed["heading_deg"][first]),
        init_speed=max(float(observed["ground_speed_mps"][first]), 1.0),
    )
    if not rows:
        raise SystemExit("simulation ended before producing any log rows")

    # Put the simulated blackbox on the source log's timeline.
    for row in rows:
        row[0] = round(row[0] + start, 4)

    out = Path(args.out) if args.out else Path.cwd() / f"{args.flight.stem}_replay"
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(f"{out}_blackbox.csv")
    page_path = Path(f"{out}_3d.html")
    write_blackbox(csv_path, rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")

    subprocess.run([
        sys.executable, str(HERE / "pilot3_flight_page.py"),
        page_spec(args.flight, "Observed"), page_spec(csv_path, f"Simulated PWM replay ({AIRFRAME})"),
        "-o", str(page_path.resolve()), "--title", f"{args.flight.stem}: observed vs simulated PWM replay",
    ], cwd=HERE, check=True)
    print(f"wrote {page_path}")


if __name__ == "__main__":
    main()
