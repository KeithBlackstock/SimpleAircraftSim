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
FLIGHTS = {  # file, flying window, flown roll gains
    "F17": ("pilot3_blackbox_17.csv", None, 40.3, (2.0, 0.2)),
    "F19": ("pilot3_blackbox_19.csv", None, 49.75, (2.0, 0.2)),
    "F21": ("pilot3_blackbox_21.csv", None, 25.9, (2.0, 0.5)),
    "F23": ("pilot3_blackbox_23.csv", None, None, (1.5, 0.15)),
}
SLOPE_FLIGHT = 0.0316   # F23: (tan 15 - tan(-41)) / (64 - 28 us); bank from air-relative turn rate


# ---- sim runs -------------------------------------------------------------
REQUEST = C.StepSequence([(2.0, 30.0), (8.0, 0.0), (12.0, -30.0), (18.0, 0.0)])


class Const:
    def __init__(self, v): self.v = v
    def update(self, t): return self.v


def sim_dynamics(kp, kd):
    rows = M.simulate(2, 22.0, kp=kp, kd=kd, roll_schedule=REQUEST, start_altitude=500.0, verbose=False)
    L = np.array(rows, float); col = {k: L[:, i] for i, k in enumerate(M.LOG_COLS)}
    t, roll, elev = col["elapsed_s"], col["roll_deg"], col["elev_us"]
    m = t > 1.5
    out = dynamics(t[m], roll[m], elev[m])
    out["max_roll"] = np.abs(roll).max()
    out["crashed"] = len(rows) < 22.0 * 50 - 2
    return out


def sim_slope():
    """Open-loop constant common command, +/-20 us; bank from turn rate."""
    tans = []
    for e in (+20.0, -20.0):
        rows = M.simulate(1, 14.0, elev_schedule=Const(e), start_altitude=500.0, verbose=False)
        L = np.array(rows, float); col = {k: L[:, i] for i, k in enumerate(M.LOG_COLS)}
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
