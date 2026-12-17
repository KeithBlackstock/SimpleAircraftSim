"""Fly SimpleModel live with a gamepad (PS4 DualShock or any standard pad).

The physics runs here in real time (Aircraft.step, 100 Hz) under the Pilot-3
firmware's Stability Assist Mode (SAM); a browser page renders the aircraft
with Three.js and reads the gamepad through the Gamepad API, exchanging
sticks and state with this process over a local websocket.

Controls (Mode 2, like the transmitter):
    Right stick X     roll request   (ch1, common slot)
    Right stick Y     pitch request  (ch2; push = nose down)
    D-pad up/down     latching throttle (hold to adjust, release to keep setting)
    Triangle          camera: ground pilot / chase
    Options           reset (also automatic 2 s after a crash)
Keyboard fallback: arrows = sticks, W/S = throttle, [ / ] = trim, C = camera, R = reset.

Usage:
    python fly.py                                   # Glass Box physics and mesh
    python fly.py --airframe foamfly --model animation_aircraft.obj --model-frame animation
"""

import argparse
import asyncio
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
    # FF_OBJ.obj (Onshape): same axes as animation, in metres.
    "ff_onshape": (1.0, [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], [0.0, -0.028, 0.035]),
    # glassbox_aircraft.obj (GB_OBJ, Onshape): metres, +x = nose, +y = left wing, +z = up.
    "gb_onshape": (1.0, [[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0.078, 0.0, 0.035]),
}

PHYS_DT = 0.01          # 100 Hz physics (SimpleModel.dt)
SEND_HZ = 60.0
CRASH_RESET_S = 2.0
START = {"altitude": 10.0, "speed": 10.0, "heading_deg": 0.0}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--airframe", default="glassbox", help="SimpleCalculator preset (default glassbox)")
    ap.add_argument("--model", default=str(HERE / "glassbox_aircraft.obj"), help="OBJ mesh to render")
    ap.add_argument("--model-frame", choices=sorted(MODEL_FRAMES), default="gb_onshape",
                    help="axes/units of the mesh (default gb_onshape)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    return ap.parse_args()


class LiveSim:
    def __init__(self, M, C, np, model_frame):
        self.M, self.C, self.np = M, C, np
        self.sam_cfg = dict(C.LEVELER_DEFAULTS)
        scale, body_from_mesh, cg = model_frame
        self.mesh_scale = scale
        self.body_from_mesh = np.array(body_from_mesh, float)
        self.mesh_cg = np.array(cg, float)
        # three.js world (x east, y up, z south) from NED
        self.three_from_ned = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float)
        self.sticks = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0}
        self.reset()

    def reset(self):
        self.ac = self.M.Aircraft(START["altitude"], START["speed"], None, 0.0, START["heading_deg"])
        self.crash_time = None
        self.last = {}

    def step(self):
        np, C = self.np, self.C
        ac = self.ac
        if ac.crashed:
            return
        _, theta, phi = ac.euler()
        phi_dot, theta_dot = ac.euler_rates()
        elev_stick = self.sticks["roll"] * C.STICK_FULL_US
        rud_stick = self.sticks["pitch"] * C.STICK_FULL_US
        elev, rud, roll_t, pitch_t = C.sam(self.sam_cfg, elev_stick, rud_stick,
                                           math.degrees(phi), math.degrees(theta),
                                           math.degrees(phi_dot), math.degrees(theta_dot))
        info = ac.step(PHYS_DT, elev, rud, self.sticks["throttle"])
        if info is not None:
            self.last = dict(info, elev=elev, rud=rud, roll_t=roll_t, pitch_t=pitch_t)
        if ac.crashed:
            self.crash_time = time.monotonic()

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
            "throttle": round(self.sticks["throttle"], 3),
            "trim_deg": self.sam_cfg["trim_pitch_deg"],
            "crashed": ac.crashed,
        }


async def run(args):
    os.environ["SIM_AIRFRAME"] = args.airframe
    sys.path.insert(0, str(HERE))
    import numpy as np
    from aiohttp import web, WSMsgType
    import SimpleModel as M
    import SimpleControls as C
    import SimpleCalculator as calc

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"model not found: {model_path}")
    sim = LiveSim(M, C, np, MODEL_FRAMES[args.model_frame])
    clients = set()

    async def index(_):
        return web.FileResponse(HERE / "fly.html")

    async def model(_):
        return web.FileResponse(model_path, headers={"Content-Type": "text/plain"})

    async def ws_handler(request):
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        clients.add(ws)
        await ws.send_json({"type": "hello", "airframe": calc.AIRFRAME,
                            "mass_g": round(calc.mass * 1000), "model": model_path.name})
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
                elif kind == "trim":
                    c = sim.sam_cfg
                    c["trim_pitch_deg"] = max(-15.0, min(20.0, c["trim_pitch_deg"] + float(d.get("delta", 0.0))))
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

    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/model.obj", model), web.get("/ws", ws_handler)])
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", args.port)
    await site.start()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"SimpleAircraftSim live: {calc.AIRFRAME}, {calc.mass * 1000:.0f} g, mesh {model_path.name}")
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
