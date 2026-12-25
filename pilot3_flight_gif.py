#!/usr/bin/env python3
"""
pilot3_flight_gif.py: animate a Pilot-3 blackbox CSV as a 3D GIF.

The aircraft model flies along the GPS track at the logged heading, pitch and
roll, and a ribbon (the wing's span, same width as the model) trails behind it
for the last N seconds, fading out. The scene uses true vertical scale and a
fixed camera.

Usage:
    python3 pilot3_flight_gif.py pilot3_blackbox_12.csv animation_aircraft.obj -o flight12.gif
    python3 pilot3_flight_gif.py log.csv model.obj --end 47.7 --trail 10

Requires: numpy, scipy, matplotlib, pillow. ffmpeg is optional (used if on PATH
for a smaller, cleaner GIF; Pillow is the fallback).

CSV columns used: seq, elapsed_s, ground_speed_mps, heading_deg, pitch_deg,
roll_deg, roll_target_deg, baro_altitude_m, gps_lat_deg, gps_lon_deg.
"""
import argparse, math, os, shutil, struct, subprocess, sys, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


# ----------------------------------------------------------------------------
# Log loading and clean-up
# ----------------------------------------------------------------------------
def number(text):
    """A CSV cell as a float; NaN when blank or text (targets in direct mode, the sim's mode columns)."""
    try:
        return float(text)
    except ValueError:
        return math.nan


def load_csv(path):
    import csv
    rows = list(csv.DictReader(open(path)))
    if not rows:
        sys.exit(f"{path}: no rows")
    return {k: np.array([number(r[k]) for r in rows]) for k in rows[0]}


def prepare(d, end_time=None, launch_speed=2.5):
    """Return per-sample arrays in flight-controller time, trimmed to the flight."""
    # Time from the FC loop counter: Wi-Fi delivers frames in bursts, so the
    # PC receive time (elapsed_s) bunches samples together and kinks the track.
    s, te = d["seq"], d["elapsed_s"]
    t = te[0] + (s - s[0]) * (te[-1] - te[0]) / (s[-1] - s[0])
    keep = np.ones(len(t), bool) if end_time is None else (t <= end_time)
    d = {k: v[keep] for k, v in d.items()}
    t = t[keep]
    v = d["ground_speed_mps"]
    if not np.any(v > launch_speed):
        sys.exit("never exceeds launch speed: no flight found")
    L = int(np.argmax(v > launch_speed))           # throw / launch
    lat, lon = d["gps_lat_deg"], d["gps_lon_deg"]
    N = (lat - lat[L]) * 111320.0
    E = (lon - lon[L]) * 111320.0 * math.cos(math.radians(lat[L]))
    z = d["baro_altitude_m"]
    # Ground reference: the first 2 s, on the ground. Sim logs already hold height above ground
    # and often start in flight.
    z0 = 0.0 if "sim_t_s" in d else np.median(z[t < t[0] + 2.0])
    z = np.array([np.median(z[max(0, i - 2):i + 3]) for i in range(len(z))]) - z0
    hd = d["heading_deg"].copy()
    # Below 5 m/s the FC heading is the magnetometer, which jumps when it hands
    # over to GPS course. At the throw, hold the first GPS course back to launch;
    # later in flight, use the GPS track direction from position instead.
    fast = np.where(v[L:] > 5)[0]
    if len(fast):
        k5 = L + int(fast[0])
        hd[max(0, L - 1):k5] = hd[k5]
        for i in range(k5, len(t)):
            if v[i] < 5:
                m = (t >= t[i] - 0.4) & (t <= t[i] + 0.4)
                if m.sum() >= 3:
                    hd[i] = math.degrees(math.atan2(np.polyfit(t[m], E[m], 1)[0],
                                                    np.polyfit(t[m], N[m], 1)[0])) % 360
    i0 = max(0, L - 1)
    sl = slice(i0, len(t))
    out = dict(t=t[sl], e=E[sl], n=N[sl], z=z[sl], v=v[sl], hd=hd[sl],
               roll=d["roll_deg"][sl], pitch=d["pitch_deg"][sl], rt=d["roll_target_deg"][sl])
    ok = np.r_[True, np.diff(out["t"]) > 1e-6]      # drop duplicate times
    return {k: a[ok] for k, a in out.items()}


def resample(p, dt=0.05):
    """20 Hz shape-preserving splines, lightly smoothed (bridges dropouts)."""
    t = p["t"]
    tq = np.arange(t[0], t[-1], dt)
    P = lambda y: PchipInterpolator(t, y)(tq)
    hd = np.degrees(np.unwrap(np.radians(p["hd"])))
    z = gaussian_filter1d(P(p["z"]), 2)
    v = np.hypot(P(p["v"]), np.gradient(z, tq))
    return dict(
        t=tq,
        e=gaussian_filter1d(P(p["e"]), 1.5), n=gaussian_filter1d(P(p["n"]), 1.5),
        z=z, v=v,
        roll=gaussian_filter1d(P(p["roll"]), 2), pitch=gaussian_filter1d(P(p["pitch"]), 2),
        psi=gaussian_filter1d(P(hd), 2), rt=P(p["rt"]) if np.isfinite(p["rt"]).all() else p["rt"][np.searchsorted(t, tq, side="right") - 1])   # blank in direct mode


# ----------------------------------------------------------------------------
# Aircraft model
# ----------------------------------------------------------------------------
def load_mesh(path):
    """Triangles (n,3,3) from an OBJ (any polygons) or a binary/ASCII STL."""
    if path.lower().endswith(".obj"):
        V, F = [], []
        for line in open(path):
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                V.append([float(x) for x in p[1:4]])
            elif p[0] == "f":
                idx = [int(q.split("/")[0]) for q in p[1:]]
                idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                F += [(idx[0], idx[j], idx[j + 1]) for j in range(1, len(idx) - 1)]
        return np.array(V)[np.array(F)]
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0] if len(b) >= 84 else 0
    if len(b) == 84 + 50 * n:                      # binary STL
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        return np.frombuffer(b, dtype=dt, count=n, offset=84)["v"].astype(float)
    pts = [[float(x) for x in l.split()[1:4]] for l in b.decode(errors="ignore").splitlines()
           if l.strip().startswith("vertex")]
    return np.array(pts).reshape(-1, 3, 3)


AXES = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}


def orient_mesh(tri, forward, right, up):
    """Re-express the mesh as (right, forward, up) = (+x, +y, +z), centred on its bounding box."""
    cols = []
    for a in (right, forward, up):
        i, sgn = AXES[a]
        cols.append(sgn * tri[:, :, i])
    m = np.stack(cols, axis=2)
    lo, hi = m.reshape(-1, 3).min(0), m.reshape(-1, 3).max(0)
    m -= (lo + hi) / 2
    span = hi[0] - lo[0]
    return m, span


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def body_axes(psi, th, ph):
    """World (E, N, U) unit vectors of the right wing, nose and up for heading/pitch/roll (rad)."""
    r = np.stack([np.sin(psi) * np.sin(th) * np.sin(ph) + np.cos(psi) * np.cos(ph),
                  np.cos(psi) * np.sin(th) * np.sin(ph) - np.sin(psi) * np.cos(ph),
                  -np.cos(th) * np.sin(ph)], axis=-1)
    f = np.stack([np.sin(psi) * np.cos(th), np.cos(psi) * np.cos(th), np.sin(th)], axis=-1)
    return r, f, np.cross(r, f)


def render(R, mesh, span, out, a):
    M = len(R["t"])
    ps, th, ph = (np.radians(R[k]) for k in ("psi", "pitch", "roll"))
    rv, fv, uv = body_axes(ps, th, ph)
    W = a.width / 2
    taper = np.clip((R["t"] - R["t"][0]) / 0.3, 0, 1)[:, None]   # widen over the throw
    C = np.stack([R["e"], R["n"], R["z"]], axis=1)
    Lp, Rp = C - W * taper * rv, C + W * taper * rv

    cmap = plt.get_cmap("coolwarm")
    vmin, vmax = a.speed_range
    quads = np.stack([Lp[:-1], Rp[:-1], Rp[1:], Lp[1:]], axis=1)
    cols = np.array(cmap(np.clip((R["v"][1:] - vmin) / (vmax - vmin), 0, 1)))
    cols[uv[1:, 2] < 0, :3] = 0.62                  # past 90 deg of bank: grey underside

    sc = a.width / span                              # model span = ribbon width
    nrm = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.35, -0.55, 0.76]); light /= np.linalg.norm(light)
    base = np.array([0.30, 0.34, 0.40])

    pad = 3
    pts = np.vstack([Lp, Rp])
    ex = (pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ny = (pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    zz = (0, pts[:, 2].max() + 2)

    dt = R["t"][1] - R["t"][0]
    TRAIL, FADE = int(a.trail / dt), max(1, int(a.fade / dt))
    step = max(1, int(round(a.step / dt)))
    frames = list(range(2, M, step))
    ink, mute = "#10131a", "#5b6270"
    tmp = tempfile.mkdtemp(prefix="p3gif_")
    fig = plt.figure(figsize=(a.size[0] / 100, a.size[1] / 100), dpi=100)
    for fi, k in enumerate(frames):
        target = f"{R['rt'][k]:+4.0f}°" if np.isfinite(R["rt"][k]) else "   –"
        fig.clf()
        ax = fig.add_axes([-0.04, 0.07, 1.04, 0.93], projection="3d", computed_zorder=False)
        ax.set_xlim(*ex); ax.set_ylim(*ny); ax.set_zlim(*zz)
        ax.set_box_aspect((ex[1] - ex[0], ny[1] - ny[0], zz[1] - zz[0]), zoom=a.zoom)  # true scale
        ax.view_init(elev=a.elev, azim=a.azim)
        k0 = max(0, k - TRAIL)
        ax.plot(R["e"], R["n"], np.zeros(M), color="#e3e5ea", lw=1)                  # full ground track
        ax.plot(R["e"][k0:k + 1], R["n"][k0:k + 1], np.zeros(k + 1 - k0), color="#b9bec8", lw=1.5)
        alpha = lambda idx: np.clip((idx - (k - TRAIL)) / FADE, 0, 1)
        fc = cols[k0:k].copy(); fc[:, 3] = alpha(np.arange(k0, k))
        ax.add_collection3d(Poly3DCollection(quads[k0:k], facecolors=fc, edgecolors="none", linewidths=0))
        for P in (Lp, Rp):
            idx = np.arange(max(k0, 1), k + 1)
            seg = np.stack([P[idx - 1], P[idx]], axis=1)
            rc = np.tile(matplotlib.colors.to_rgba("#0b4f8a"), (len(seg), 1)); rc[:, 3] = alpha(idx)
            ax.add_collection3d(Line3DCollection(seg, colors=rc, linewidths=1.2))
        ax.scatter([R["e"][0]], [R["n"][0]], [R["z"][0]], color="#0b4f8a", s=20)
        Rm = np.stack([rv[k], fv[k], uv[k]], axis=1)                    # model -> world
        poly = mesh @ Rm.T * sc + C[k]
        shade = 0.35 + 0.65 * np.abs((nrm @ Rm.T) @ light)
        pc = np.c_[np.clip(np.outer(shade, base), 0, 1), np.ones(len(shade))]
        ax.add_collection3d(Poly3DCollection(poly, facecolors=pc, edgecolors="none", linewidths=0))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False; axis.pane.set_edgecolor("#e3e5ea")
            axis._axinfo["grid"]["color"] = "#eceef2"
            axis.label.set_color(mute); axis.set_tick_params(colors=mute, labelsize=8)
        ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)"); ax.set_zlabel("Alt (m)")
        fig.text(0.04, 0.06, f"t {R['t'][k] - R['t'][0]:5.1f} s   speed {R['v'][k]:4.1f} m/s   "
                 f"roll {R['roll'][k]:+5.0f}°  (target {target})   pitch {R['pitch'][k]:+4.0f}°",
                 fontsize=10, color=ink, family="monospace")
        fig.savefig(os.path.join(tmp, f"f{fi:04d}.png"), facecolor="white")
        if fi % 20 == 0:
            print(f"  frame {fi + 1}/{len(frames)}", file=sys.stderr)
    plt.close(fig)
    encode(tmp, len(frames), a.fps, out)
    shutil.rmtree(tmp, ignore_errors=True)


def encode(folder, n, fps, out):
    pat = os.path.join(folder, "f%04d.png")
    if shutil.which("ffmpeg"):
        pal = os.path.join(folder, "pal.png")
        try:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", pat,
                            "-vf", "palettegen=max_colors=128:stats_mode=diff", pal], check=True, capture_output=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", pat, "-i", pal,
                            "-lavfi", "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                            "-loop", "0", out], check=True, capture_output=True)
            return
        except (subprocess.CalledProcessError, OSError):
            print("ffmpeg can't make the GIF (builds before 2015 lack palettegen); using Pillow", file=sys.stderr)
    from PIL import Image
    ims = [Image.open(pat % i).convert("RGB").quantize(colors=128) for i in range(n)]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="pilot3 blackbox CSV")
    ap.add_argument("model", help="aircraft mesh (.obj or .stl)")
    ap.add_argument("-o", "--out", default=None, help="output GIF (default: <csv name>.gif)")
    ap.add_argument("--end", type=float, default=None,
                    help="drop samples after this log time (s), e.g. a crash or link loss")
    ap.add_argument("--trail", type=float, default=10.0, help="ribbon length shown (s)")
    ap.add_argument("--fade", type=float, default=2.5, help="fade-out length at the ribbon's tail (s)")
    ap.add_argument("--width", type=float, default=3.2, help="ribbon width = drawn wingspan (m)")
    ap.add_argument("--step", type=float, default=0.2, help="flight seconds per frame")
    ap.add_argument("--fps", type=int, default=15, help="GIF frame rate")
    ap.add_argument("--speed-range", type=float, nargs=2, default=(4, 15), help="colour scale, m/s")
    ap.add_argument("--elev", type=float, default=24); ap.add_argument("--azim", type=float, default=-55)
    ap.add_argument("--zoom", type=float, default=1.28)
    ap.add_argument("--size", type=int, nargs=2, default=(840, 600), help="pixels")
    ap.add_argument("--model-forward", default="-y", choices=AXES, help="mesh axis pointing at the nose")
    ap.add_argument("--model-right", default="-x", choices=AXES, help="mesh axis pointing to the right wing")
    ap.add_argument("--model-up", default="+z", choices=AXES, help="mesh axis pointing up")
    a = ap.parse_args()
    out = a.out or os.path.splitext(os.path.basename(a.csv))[0] + ".gif"

    p = prepare(load_csv(a.csv), end_time=a.end)
    R = resample(p)
    mesh, span = orient_mesh(load_mesh(a.model), a.model_forward, a.model_right, a.model_up)
    print(f"flight {R['t'][-1] - R['t'][0]:.1f} s, {len(mesh)} triangles, model span {span:.1f} units", file=sys.stderr)
    render(R, mesh, span, out, a)
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
