"""Fit Cl_r and Cn_p by matching simulated closed-loop roll behaviour to the
flight logs, using the same measurements on both (no roll-bias term).

Measures, identical for logs and sim:
  delay, gain : roll rate vs common command, best lag (0-0.55 s), both
                high-passed with a 2 s moving average, 0.05 s grid
  freq        : dominant roll oscillation, 0.3-3 Hz, after the same high-pass
  slope       : d(tan bank)/d(common command), bank from turn rate (bias-free:
                a difference between two turns)

Usage: python3 fit_lateral.py <flight csv dir>
"""
import csv, math, sys, itertools, importlib
import numpy as np

import SimpleDatums as datums
import SimpleModel as M
import SimpleControls as C
from SimpleActuators import pitch_deg_to_rud_us


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def series(d, t0=None, t1=None):
    """Flight-controller time (from seq when present), flying samples only."""
    s, te = d["seq"], d["elapsed_s"]
    t = te[0] + (s - s[0]) * (te[-1] - te[0]) / (s[-1] - s[0])
    m = d["ground_speed_mps"] > 5
    if t0 is not None:
        m &= t >= t0
    if t1 is not None:
        m &= t <= t1
    com = (d["pwm_s1_us"] + d["pwm_s4_us"]) / 2 - 1500   # = -elev
    return t[m], d["roll_deg"][m], -com[m]


def dynamics(t, roll, elev):
    tq = np.arange(t[0] + 0.3, t[-1], 0.05)
    r = np.interp(tq, t, roll)
    c = np.interp(tq, t, elev)
    rate = np.gradient(r, 0.05)
    hp = lambda a: a - np.convolve(a, np.ones(40) / 40, "same")
    best = None
    for lag in range(0, 12):
        x = c[:len(c) - lag]; y = rate[lag:]
        X, Y = hp(x)[20:-20], hp(y)[20:-20]
        g = np.dot(X, Y) / np.dot(X, X); cc = np.corrcoef(X, Y)[0, 1]
        if best is None or cc > best[2]:
            best = (lag * 0.05, g, cc)
    rr = hp(r)
    P = np.abs(np.fft.rfft(rr - rr.mean())); f = np.fft.rfftfreq(len(rr), 0.05)
    band = (f > 0.3) & (f < 3)
    return dict(delay=best[0], gain=best[1], corr=best[2], freq=f[band][np.argmax(P[band])], hf_sd=rr.std())


# ---- flight targets -------------------------------------------------------
FLIGHTS = {  # original flight number: renumbered file, flying window, flown roll gains
    "F17": ("pilot3_blackbox_1.csv", None, 40.3, (2.0, 0.2)),
    "F19": ("pilot3_blackbox_2.csv", None, 49.75, (2.0, 0.2)),
    "F21": ("pilot3_blackbox_3.csv", None, 25.9, (2.0, 0.5)),
    "F23": ("pilot3_blackbox_4.csv", None, None, (1.5, 0.15)),
}
SLOPE_FLIGHT = 0.0316   # F23: (tan 15 - tan(-41)) / (64 - 28 us); bank from air-relative turn rate


# ---- sim runs -------------------------------------------------------------
DT, LOG_EVERY = 0.01, 2       # 100 Hz physics, 50 Hz samples
SPEED_SETPOINT, SPEED_KP = 12.0, 10.0
ROLL_MAX_OUT_US = 250.0
REQUEST = [(2.0, 30.0), (8.0, 0.0), (12.0, -30.0), (18.0, 0.0)]     # (from time, roll request deg)


def pitch_trim_us(speed, thrust):
    """Constant rud_us that trims level flight at `speed`: the tail cancels Cm0,
    the Cm_alpha moment at the level-flight alpha, and the thrust-line moment."""
    q = 0.5 * datums.rho * speed ** 2
    cl_level = datums.mass * datums.g / (q * datums.wing_area)
    alpha = math.radians(datums.alpha_0_deg) + cl_level / datums.Cl_alpha
    m_aero = q * datums.wing_area * datums.MAC * (datums.Cm0 + datums.Cm_alpha * alpha)
    m_thrust = -thrust * math.cos(math.radians(datums.phi_T_deg)) * datums.h_T
    q_tail = 0.5 * datums.rho * M.tail_speed([speed, 0.0, 0.0], thrust) ** 2
    k = (q_tail * datums.tail_area * datums.tail_lift_slope * datums.tail_tau * datums.l_t
         * math.cos(math.radians(datums.tail_cant_deg)))          # N*m per rad of pitch deflection
    return pitch_deg_to_rud_us(math.degrees(-(m_aero + m_thrust) / k))


def simulate(total_time, elev_law):
    """Fly from 500 m at fixed pitch trim with a speed hold.
    elev_law(t, roll_deg, roll_rate_dps) -> elev_us. Returns columns as arrays."""
    ac = M.Aircraft(500.0, 10.0)
    rud = pitch_trim_us(SPEED_SETPOINT, datums.k_drag * SPEED_SETPOINT ** 2)
    speed, step, rows = 10.0, 0, []
    while ac.t < total_time - DT / 2 and not ac.crashed:
        roll, rate = math.degrees(ac.euler()[2]), math.degrees(ac.euler_rates()[0])
        thrust = float(np.clip(SPEED_KP * (SPEED_SETPOINT - speed), 0.0, datums.thrust))
        elev = elev_law(ac.t + DT, roll, rate)
        v_n, v_e = ac.velocity[:2]
        info = ac.step(DT, elev, rud, thrust / datums.thrust)
        if info is None:
            break
        speed = info["speed"]
        if step % LOG_EVERY == 0:
            rows.append([round(ac.t, 4), roll, elev, math.degrees(math.atan2(v_e, v_n)) % 360.0, math.hypot(v_n, v_e)])
        step += 1
    return dict(zip(("elapsed_s", "roll_deg", "elev_us", "heading_deg", "ground_speed_mps"), np.array(rows, float).T))


def sim_dynamics(kp, kd):
    def roll_loop(t, roll_deg, rate_dps):
        request = next((v for t0, v in reversed(REQUEST) if t >= t0), 0.0)
        return float(np.clip(-(C.soft_p(kp, roll_deg - request) + kd * rate_dps), -ROLL_MAX_OUT_US, ROLL_MAX_OUT_US))
    col = simulate(22.0, roll_loop)
    t, roll, elev = col["elapsed_s"], col["roll_deg"], col["elev_us"]
    m = t > 1.5
    out = dynamics(t[m], roll[m], elev[m])
    out["max_roll"] = np.abs(roll).max()
    out["crashed"] = len(t) < 22.0 * 50 - 2
    return out


def sim_slope():
    """Open-loop constant common command, +/-20 us; bank from turn rate."""
    tans = []
    for e in (+20.0, -20.0):
        col = simulate(14.0, lambda *_: e)
        t = col["elapsed_s"]; m = t > 9.0
        if m.sum() < 20 or np.abs(col["roll_deg"]).max() > 75:
            return float("nan")              # spiral diverged / crashed
        hd = np.unwrap(np.radians(col["heading_deg"][m]))
        rate = np.polyfit(t[m], hd, 1)[0]
        tans.append(col["ground_speed_mps"][m].mean() * rate / datums.g)
    return (tans[0] - tans[1]) / 40.0


def set_params(cl_r, cn_p):
    datums.Cl_r = cl_r
    datums.Cn_p = cn_p


if __name__ == "__main__":
    fdir = sys.argv[1] if len(sys.argv) > 1 else "."
    if len(sys.argv) > 2:                       # optional: deg of throw at +/-500 us
        datums.surface_max_deg = float(sys.argv[2])
    print(f"surface throw {datums.surface_max_deg:g} deg at +/-500 us "
          f"({datums.surface_max_deg / 500:.3f} deg/us)")
    targets = {}
    print("flight targets")
    for k, (f, t0, t1, gains) in FLIGHTS.items():
        m = dynamics(*series(load(f"{fdir}/{f}"), t0, t1))
        targets[k] = (gains, m)
        print(f"  {k} Kp {gains[0]} Kd {gains[1]}: delay {m['delay']:.2f} s  gain {m['gain']:.2f}  "
              f"freq {m['freq']:.2f} Hz  hf_sd {m['hf_sd']:.0f} deg")
    print(f"  slope (F23) {SLOPE_FLIGHT:.4f} per us")

    gain_sets = sorted({g for g, _ in targets.values()})
    def tgt(gs, key):
        return np.mean([m[key] for g, m in targets.values() if g == gs])

    results = []
    for cl_r, cn_p in itertools.product(np.round(np.arange(-0.04, 0.241, 0.02), 3),
                                        np.round(np.arange(-0.50, 0.201, 0.05), 3)):
        set_params(cl_r, cn_p)
        sl = sim_slope()
        cost, detail = 0.0, {}
        cost += 2.0 * (math.log(sl / SLOPE_FLIGHT) ** 2 if sl > 0 else 9.0)
        for gs in gain_sets:
            s = sim_dynamics(*gs); detail[gs] = s
            cost += (math.log(max(s["freq"], 0.05) / tgt(gs, "freq"))) ** 2
            cost += (math.log(max(s["gain"], 1e-3) / tgt(gs, "gain"))) ** 2
            cost += ((s["delay"] - tgt(gs, "delay")) / 0.1) ** 2
            cost += 3.0 if s["crashed"] else 0.0
        results.append((cost, cl_r, cn_p, sl, detail))
    results.sort(key=lambda r: r[0])
    print("\nbest fits (cost, Cl_r, Cn_p, slope, then per gain set: delay/gain/freq/max roll)")
    for cost, cl_r, cn_p, sl, det in results[:8]:
        per = "  ".join(f"[{gs[0]}/{gs[1]}] {d['delay']:.2f}s {d['gain']:.2f} {d['freq']:.2f}Hz {d['max_roll']:.0f}deg"
                        for gs, d in det.items())
        print(f"{cost:7.2f}  Cl_r {cl_r:+.3f}  Cn_p {cn_p:+.3f}  slope {sl:.4f}  {per}")
    np.save("fit_lateral_results.npy", np.array([(r[0], r[1], r[2], r[3]) for r in results]))
