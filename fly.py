"""Fly SimpleModel live with a gamepad (PS4 DualShock or any standard pad).

The physics runs here in real time (Aircraft.step, 100 Hz) under the Pilot-3
firmware's Stability Assist Mode (SAM) or its direct mode; a browser page renders the aircraft
with Three.js and reads the gamepad through the Gamepad API, exchanging
sticks and state with this process over a local websocket.

Controls (Mode 2, like the transmitter):
    Right stick X     roll request   (ch1, common slot)
    Right stick Y     pitch request  (ch2; push = nose down)
    Left stick        orbit camera (C key returns to chase)
    D-pad up/down     latching throttle (hold to adjust, release to keep setting)
    Options           reset (also automatic 2 s after a crash)
    Circle            SAM / direct mode (also the HUD button)
    Triangle          fly mission on/off (PATH + Cruise; also the HUD button)
    Square            blackbox log start/stop (also the HUD button); saves logs/sim_blackbox_*.csv
Keyboard fallback: arrows = sticks, W/S = throttle, [ / ] = trim, R = reset, X = SAM/direct, M = mission, L = log.

Usage:
    python fly.py                                   # Glass Box physics and mesh
    python fly.py --airframe foamfly --model animation_aircraft.obj --model-frame animation
"""

import argparse
import asyncio
import importlib
import json
import math
import os
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Mesh frames: (scale to metres, body-from-mesh axis matrix, CG in mesh units).
# Body axes are x fwd, y right, z down.
MODEL_FRAMES = {
    # animation_aircraft.obj: cm, +x = left wing, -y = nose, +z = up.
    "animation": (0.01, [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], [0.0, -2.8, 3.5]),
    # glassbox_aircraft.obj (GB_OBJ, Onshape): metres, +x = nose, +y = left wing, +z = up.
    "gb_onshape": (1.0, [[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0.078, 0.0, 0.035]),
}

# Hinge lines measured from the STEP (Designer/LaunchLab/Aero_animation/
# measure_hinges.py -> hinges.json), keyed by part name, in mesh units. They
# replace prepare_mesh's vertex-fit estimate; meshes without an entry here
# (Glass Box: no STEP measurement yet) use the estimate.
MEASURED_HINGES = {
    "animation": {
        "surface_L": {"point": [4.1012, 18.2812, 2.2877], "axis": [0.710552, -0.001805, 0.703642]},
        "surface_R": {"point": [-4.1012, 18.2812, 2.2877], "axis": [-0.710552, -0.001805, 0.703642]},
    },
}

PHYS_DT = 0.01          # 100 Hz physics
LOG_HZ = 50.0           # blackbox rows per second (firmware logs at ~10 Hz)
LOG_DIR = HERE / "logs"
# Same leading columns as the firmware dashboard's blackbox CSV (Pilot_3
# tools/dashboard.html, rates from 459628f), then the SAM config, then
# sim-only truth the real aircraft can't log.
LOG_COLS = ["elapsed_s", "seq", "pitch_deg", "pitch_target_deg", "pitch_rate_dps", "roll_deg",
            "roll_target_deg", "roll_rate_dps", "heading_deg", "ground_speed_mps", "baro_altitude_m",
            "pwm_s1_us", "pwm_s4_us", "pwm_s2_us", "gps_lat_deg", "gps_lon_deg",
            "pitch_kp", "roll_kp", "pitch_kd", "roll_kd", "pitch_ff", "roll_ff", "max_pitch_deg", "max_roll_deg",
            "sim_t_s", "airspeed_mps", "alpha_deg", "beta_deg", "p_dps", "q_dps", "r_dps",
            "elev_us", "rud_us", "d1_deg", "d4_deg", "q_tail_pa", "s1_aoa_deg", "s4_aoa_deg", "throttle", "stick_roll", "stick_pitch",
            "cl_left", "cl_right", "crashed", "mission", "path_leg", "mode",
            "wind_enabled", "wind_speed_mps", "gust_speed_mps", "gust_period_s", "wind_total_mps"]
SEND_HZ = 60.0
CRASH_RESET_S = 2.0
START = {"altitude": 10.0, "speed": 10.0, "heading_deg": 0.0}
# Slalom waypoints (east, north) in m: alternate sides of the pine line in fly.html.
# PATH captures them by horizontal distance and holds the altitude it was engaged at;
# MISSION_ALT is only the height the waypoint cylinders are drawn at.
MISSION = [(15.0, 180.0), (75.0, 360.0), (15.0, 540.0)]
MISSION_ALT = 15.0
SENSOR_DT = 0.1         # GPS and baro updates reach PATH and Cruise at 10 Hz, as on the plane
BARO_LPF_HZ = 1.0       # firmware kAltitudeLpfHz


def prepare_mesh(path, body_from_mesh, np, measured=None):
    """Read an OBJ, give every part (`g` groups for Onshape exports, else `o`
    objects) its own uniquely named `o`, and find the hinge of each control
    surface (parts named *surface*). Returns (obj_text, surfaces); each
    surface has, in mesh units: hinge point, hinge axis (positive rotation
    moves the trailing edge along +normal), normal (upward-pointing), and
    side = +1 if its normal leans to the body's right (+yaw adds deflection)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    has_g = any(l.startswith("g ") for l in lines)
    tag = "g " if has_g else "o "
    out, names, verts, part_faces, cur = [], [], [], {}, None
    for l in lines:
        if l.startswith("v "):
            verts.append([float(x) for x in l.split()[1:4]])
        if l.startswith(tag):
            cur = f"{l[2:].strip() or 'part'}_{len(names)}"
            names.append(cur)
            part_faces[cur] = []
            out.append(f"o {cur}")
            continue
        if has_g and l.startswith("o "):
            continue
        if l.startswith("f ") and cur:
            part_faces[cur].extend(int(t.split("/")[0]) for t in l.split()[1:])
        out.append(l)
    V = np.array(verts, float)
    B = np.array(body_from_mesh, float)
    fwd, right, up = B[0], B[1], -B[2]          # body axes expressed in mesh coords
    surfaces = []
    for name in names:
        if "surface" not in name.lower() or not part_faces[name]:
            continue
        idx = np.array(part_faces[name])
        idx = np.where(idx < 0, len(V) + idx, idx - 1)
        P = V[np.unique(idx)]
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        span, chord, normal = vt
        if normal @ up < 0:
            normal = -normal
        if chord @ fwd > 0:
            chord = -chord                          # chord now points aft (hinge -> TE)
        lead = ((P - c) @ chord).min()
        hinge = c + lead * chord
        m = (measured or {}).get(name.rsplit("_", 1)[0])
        if m:
            hinge, span = np.array(m["point"], float), np.array(m["axis"], float)
            span /= np.linalg.norm(span)
        if np.cross(span, chord) @ normal < 0:
            span = -span
        surfaces.append({"name": name, "hinge": hinge.round(5).tolist(), "axis": span.round(5).tolist(),
                         "normal": normal.round(4).tolist(), "side": 1 if normal @ right > 0 else -1,
                         "measured": bool(m)})
    return ("\n".join(out) + "\n").encode("utf-8"), surfaces


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--airframe", default="glassbox", help="SimpleCalculator preset (default glassbox)")
    ap.add_argument("--controls", type=str.upper, choices=("PD", "PA"),
                    default=os.environ.get("SIM_CONTROL_SCHEME", "PD").upper(),
                    help="attitude control scheme (default PD, or SIM_CONTROL_SCHEME)")
    ap.add_argument("--model", default=str(HERE / "glassbox_aircraft.obj"), help="OBJ mesh to render")
    ap.add_argument("--model-frame", choices=sorted(MODEL_FRAMES), default="gb_onshape",
                    help="axes/units of the mesh (default gb_onshape)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    return ap.parse_args()


class LiveSim:
    def __init__(self, M, C, np, model_frame):
        self.M, self.C, self.np = M, C, np
        from SimpleActuators import Ruddervators
        self.Ruddervators = Ruddervators
        self.sam_cfg = dict(C.LEVELER_DEFAULTS)
        self.log_cols = [col.replace("_kd", "_ka") for col in LOG_COLS] if C.CONTROL_SCHEME == "PA" else LOG_COLS
        self.cfg_cols = self.log_cols[16:24]
        scale, body_from_mesh, cg = model_frame
        self.mesh_scale = scale
        self.body_from_mesh = np.array(body_from_mesh, float)
        self.mesh_cg = np.array(cg, float)
        # three.js world (x east, y up, z south) from NED
        self.three_from_ned = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float)
        self.sticks = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0}
        self.wind_cfg = {"enabled": False, "wind_speed": 3.5, "gust_speed": 7.0, "gust_period": 5.0}
        self.sam = True                 # False = direct mode; like the CH6 switch, a reset leaves it alone
        self.log_rows = None            # list while recording
        self.log_t0 = 0.0
        self.log_n = 0
        self.reset()

    def reset(self):
        self.ac = self.M.Aircraft(START["altitude"], START["speed"], None, 0.0, START["heading_deg"])
        self.crash_time = None
        self.last = {}
        self.mission = False            # PATH + Cruise requested
        self.path = self.C.PathMode([(n, e) for e, n in MISSION])
        self.throttle = self.sticks["throttle"]
        self.baro_alt = START["altitude"]
        self.next_sensor_t = 0.0
        self.read_sensors()

    def read_sensors(self):
        """GPS and filtered baro as PATH and Cruise see them (ideal, but 10 Hz)."""
        ac = self.ac
        if ac.t < self.next_sensor_t - 1e-9:
            return
        self.next_sensor_t = ac.t + SENSOR_DT
        self.gps_ne = float(ac.pos[0]), float(ac.pos[1])
        v_n, v_e = float(ac.velocity[0]), float(ac.velocity[1])
        self.ground_speed = math.hypot(v_n, v_e)
        self.course_deg = math.degrees(math.atan2(v_e, v_n)) % 360.0
        a = SENSOR_DT / (1.0 / (2.0 * math.pi * BARO_LPF_HZ) + SENSOR_DT)
        self.baro_alt += a * (-float(ac.pos[2]) - self.baro_alt)

    def toggle_mission(self):
        self.mission = not self.mission
        self.sam = True                 # PATH runs on top of SAM (CH6 high)
        self.path.disengage()

    def toggle_sam(self):
        """CH6 between mid (SAM) and low (direct). Leaving SAM ends the mission."""
        self.sam = not self.sam
        self.mission = False
        self.path.disengage()

    def trim(self, presses):
        """Trim keys: SAM's pitch angle, or in direct mode the pitch subtrim (both modes fly with it)."""
        key, step, lo, hi = (("trim_pitch_deg", 0.5, -15.0, 20.0) if self.sam
                             else ("trim_pitch_us", 5.0, -200.0, 200.0))     # firmware kMaxTrimUs
        self.sam_cfg[key] = max(lo, min(hi, self.sam_cfg[key] + step * presses))

    def configure_wind(self, settings):
        if "enabled" in settings:
            self.wind_cfg["enabled"] = bool(settings["enabled"])
        for key in ("wind_speed", "gust_speed", "gust_period"):
            if key not in settings:
                continue
            try:
                value = float(settings[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                self.wind_cfg[key] = max(0.0, value)

    def mission_state(self):
        if not self.mission:
            return "off"
        if self.path.aborted:
            return "aborted"
        if self.path.tip:
            return "tip"
        return "finished" if self.path.finished else "path"

    def step(self):
        np, C, M = self.np, self.C, self.M
        ac = self.ac
        if ac.crashed:
            return
        yaw, theta, phi = ac.euler()
        phi_dot, theta_dot = ac.euler_rates()
        elev_stick = self.sticks["roll"] * C.STICK_FULL_US
        rud_stick = self.sticks["pitch"] * C.STICK_FULL_US
        attitude = (math.degrees(phi), math.degrees(theta), math.degrees(phi_dot), math.degrees(theta_dot))
        self.read_sensors()
        steer, self.throttle = None, self.sticks["throttle"]
        if self.mission:
            # GPS course at and above 5 m/s, compass heading below, as in main.cpp
            heading = self.course_deg if self.ground_speed >= 5.0 else math.degrees(yaw) % 360.0
            _, q_body, r_body = ac.omega
            heading_rate = math.degrees((q_body * math.sin(phi) + r_body * math.cos(phi)) / math.cos(theta))
            steer = self.path.step(C.PATH_DEFAULTS, *self.gps_ne, heading, heading_rate,
                                   elev_stick, rud_stick, attitude[0], self.baro_alt, self.ground_speed)
            self.throttle = C.cruise_throttle(C.CRUISE_DEFAULTS, self.ground_speed)
        if steer:
            elev, rud, roll_t, pitch_t = C.path_attitude(self.sam_cfg, *steer, *attitude)
        elif self.sam:                  # no mission, stick abort or TIP: plain SAM
            elev, rud, roll_t, pitch_t = C.sam(self.sam_cfg, elev_stick, rud_stick, *attitude)
        else:
            elev, rud, roll_t, pitch_t = C.direct(self.sam_cfg, elev_stick, rud_stick)
        omega = ac.omega.copy()
        wind = M.wind_ned(ac.t + PHYS_DT, self.wind_cfg)
        info = ac.step(PHYS_DT, elev, rud, self.throttle, wind_ned=wind)
        if info is not None:
            self.last = dict(info, elev=elev, rud=rud, roll_t=roll_t, pitch_t=pitch_t)
            if self.log_rows is not None:
                self.log_n += 1
                if self.log_n % max(1, round(1.0 / (LOG_HZ * PHYS_DT))) == 0:
                    self.log_row(theta, phi, phi_dot, theta_dot, omega, info, elev, rud, roll_t, pitch_t)
        if ac.crashed:
            self.crash_time = time.monotonic()

    def start_log(self):
        self.log_rows, self.log_n = [], 0
        self.log_t0 = time.monotonic()

    def log_row(self, theta, phi, phi_dot, theta_dot, omega, info, elev, rud, roll_t, pitch_t):
        """One blackbox row, attitude from the start of the step (as sampled
        by the controller), state truth from the step's aero info."""
        M, ac = self.M, self.ac
        yaw = ac.euler()[0]
        north, east, down = ac.pos
        v_n, v_e = ac.velocity[0], ac.velocity[1]
        s1, s4 = ac.ruddervators.pulses
        thr = self.throttle
        q_tail = 0.5 * M.datums.rho * info["tail_speed"] ** 2        # includes propwash
        s1_aoa, s4_aoa = M.tail_panel_aoa(M.body_velocity(info["speed"], info["alpha"], info["beta"]), omega)
        r = lambda x, n=3: "" if x is None else round(float(x), n)      # no targets in direct mode: blank
        self.log_rows.append([
            r(time.monotonic() - self.log_t0), len(self.log_rows),
            r(math.degrees(theta)), r(pitch_t), r(math.degrees(theta_dot)),
            r(math.degrees(phi)), r(roll_t), r(math.degrees(phi_dot)),
            r(math.degrees(yaw) % 360.0), r(math.hypot(v_n, v_e)), r(-down),
            round(s1), round(s4), round(1000.0 + 1000.0 * thr),
            f"{M.LAT0 + north / M.M_PER_DEG_LAT:.7f}", f"{M.LON0 + east / M.M_PER_DEG_LON:.7f}",
            *[self.sam_cfg[k] for k in self.cfg_cols],
            r(ac.t), r(info["speed"]), r(math.degrees(info["alpha"])), r(math.degrees(info["beta"])),
            *[r(math.degrees(w)) for w in omega],
            r(elev, 1), r(rud, 1), r(info["d1"]), r(info["d4"]),
            r(q_tail, 1), r(math.degrees(s1_aoa)), r(math.degrees(s4_aoa)), r(thr),
            r(self.sticks["roll"]), r(self.sticks["pitch"]),
            r(info["cl_left"]), r(info["cl_right"]), int(ac.crashed),
            self.mission_state(), self.path.leg, "sam" if self.sam else "direct",
            int(self.wind_cfg["enabled"]), r(self.wind_cfg["wind_speed"]),
            r(self.wind_cfg["gust_speed"]), r(self.wind_cfg["gust_period"]), r(info["wind_speed"]),
        ])

    def stop_log(self):
        """Write the capture to logs/ and return (file name, rows), or None."""
        rows, self.log_rows = self.log_rows, None
        if not rows:
            return None
        LOG_DIR.mkdir(exist_ok=True)
        name = time.strftime("sim_blackbox_%Y%m%d_%H%M%S.csv")
        lines = [",".join(self.log_cols)] + [",".join(str(v) for v in row) for row in rows]
        with open(LOG_DIR / name, "w", encoding="utf-8", newline="") as f:   # CRLF, as the firmware's
            f.write("\r\n".join(lines) + "\r\n")
        return name, len(rows)

    def state(self):
        np = self.np
        ac = self.ac
        R_ned_body = ac.attitude.as_matrix()
        R_three_body = self.three_from_ned @ R_ned_body
        Mx = R_three_body @ self.body_from_mesh * self.mesh_scale
        T = self.three_from_ned @ ac.pos - Mx @ self.mesh_cg
        m4 = np.eye(4)
        m4[:3, :3] = Mx
        m4[:3, 3] = T
        yaw, theta, phi = ac.euler()
        L = self.last
        pulses = ac.ruddervators.pulses
        return {
            "type": "state",
            "matrix": m4.T.ravel().round(5).tolist(),        # column-major for THREE.Matrix4
            "pos": (self.three_from_ned @ ac.pos).round(3).tolist(),
            "right": R_three_body[:, 1].round(5).tolist(),
            "up": (-R_three_body[:, 2]).round(5).tolist(),
            "t": round(ac.t, 2),
            "alt": round(-ac.pos[2], 2),
            "speed": round(L.get("speed", 0.0), 2),
            "roll": round(math.degrees(phi), 1),
            "pitch": round(math.degrees(theta), 1),
            "heading": round(math.degrees(yaw) % 360.0, 1),
            "alpha": round(math.degrees(L.get("alpha", 0.0)), 1),
            "beta": round(math.degrees(L.get("beta", 0.0)), 1),
            "roll_t": L.get("roll_t"), "pitch_t": L.get("pitch_t"),
            "s1": round(pulses[0]), "s4": round(pulses[1]),
            # effective ruddervator deflections (deg): pitch + = nose up, yaw + = nose right
            "pe": round(self.Ruddervators.effective(L.get("d1", 0.0), L.get("d4", 0.0))[0], 2),
            "ye": round(self.Ruddervators.effective(L.get("d1", 0.0), L.get("d4", 0.0))[1], 2),
            "throttle": round(self.throttle, 3),
            "wind_enabled": self.wind_cfg["enabled"],
            "wind_speed": self.wind_cfg["wind_speed"], "gust_speed": self.wind_cfg["gust_speed"],
            "gust_period": self.wind_cfg["gust_period"],
            "wind_current": round(float(-self.M.wind_ned(ac.t, self.wind_cfg)[0]), 3),
            "mission": self.mission_state(), "leg": self.path.leg,
            "sam": self.sam, "trim_deg": self.sam_cfg["trim_pitch_deg"], "trim_us": self.sam_cfg["trim_pitch_us"],
            "crashed": ac.crashed,
            "logging": self.log_rows is not None,
            "log_rows": len(self.log_rows) if self.log_rows is not None else 0,
        }


async def run(args):
    os.environ["SIM_AIRFRAME"] = args.airframe
    os.environ["SIM_CONTROL_SCHEME"] = args.controls
    sys.path.insert(0, str(HERE))
    import numpy as np
    from aiohttp import web, WSMsgType
    import SimpleModel as M
    C = importlib.import_module(f"Controls_{args.controls}")
    import SimpleCalculator as calc

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"model not found: {model_path}")
    sim = LiveSim(M, C, np, MODEL_FRAMES[args.model_frame])
    clients = set()

    async def index(_):
        return web.FileResponse(HERE / "fly.html", headers={"Cache-Control": "no-cache"})   # always pick up page edits

    mesh_bytes, surfaces = prepare_mesh(model_path, MODEL_FRAMES[args.model_frame][1], np,
                                        MEASURED_HINGES.get(args.model_frame))

    async def model(_):
        return web.Response(body=mesh_bytes, content_type="text/plain")

    async def ws_handler(request):
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        clients.add(ws)
        await ws.send_json({"type": "hello", "airframe": calc.AIRFRAME, "controls": C.CONTROL_SCHEME,
                            "mass_g": round(calc.mass * 1000), "model": model_path.name,
                            "surfaces": surfaces,
                            "orbs": {"en": MISSION, "alt": MISSION_ALT,
                                     "radius": C.PATH_DEFAULTS["capture_radius_m"]}})
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                d = json.loads(msg.data)
                kind = d.get("type")
                if kind == "sticks":
                    for k in ("roll", "pitch"):
                        sim.sticks[k] = max(-1.0, min(1.0, float(d.get(k, 0.0))))
                    sim.sticks["throttle"] = max(0.0, min(1.0, float(d.get("throttle", 0.0))))
                elif kind == "reset":
                    sim.reset()
                elif kind == "mission":
                    sim.toggle_mission()
                elif kind == "mode":
                    sim.toggle_sam()
                elif kind == "wind":
                    sim.configure_wind(d)
                elif kind == "log":
                    if sim.log_rows is None:
                        sim.start_log()
                    else:
                        saved = sim.stop_log()
                        await ws.send_json({"type": "log_saved", "name": saved[0] if saved else None,
                                            "rows": saved[1] if saved else 0})
                elif kind == "trim":
                    sim.trim(float(d.get("presses", 0.0)))
        finally:
            clients.discard(ws)
        return ws

    async def physics():
        acc = 0.0
        last = time.perf_counter()
        next_send = last
        while True:
            now = time.perf_counter()
            acc = min(acc + now - last, 0.25)       # don't spiral after a stall
            last = now
            while acc >= PHYS_DT:
                sim.step()
                acc -= PHYS_DT
            if sim.ac.crashed and sim.crash_time and time.monotonic() - sim.crash_time > CRASH_RESET_S:
                sim.reset()
            if now >= next_send and clients:
                next_send = now + 1.0 / SEND_HZ
                msg = json.dumps(sim.state())
                for ws in list(clients):
                    try:
                        await ws.send_str(msg)
                    except (ConnectionResetError, RuntimeError):
                        clients.discard(ws)
            await asyncio.sleep(0.002)

    async def log_file(request):
        name = request.match_info["name"]
        path = LOG_DIR / name
        if "/" in name or "\\" in name or not name.endswith(".csv") or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/model.obj", model), web.get("/ws", ws_handler),
                    web.get("/logs/{name}", log_file)])
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", args.port)
    await site.start()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"SimpleAircraftSim live: {calc.AIRFRAME}, {calc.mass * 1000:.0f} g, "
          f"{C.CONTROL_SCHEME} controls, mesh {model_path.name}")
    print(f"open {url}  (press any gamepad button on the page to connect it; Ctrl+C quits)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        await physics()
    finally:
        await runner.cleanup()


def main():
    args = parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
