"""SimpleModel — Y-tail aircraft, rigid-body sim with the ruddervator actuator chain.

Output uses the same scheme as the flight logs: the run is written as a
Pilot-3 blackbox CSV (plus a few sim-only columns), then rendered with the
same tools used for real flights:
    pilot3_flight_gif.py   3D GIF: aircraft model flying the track, fading wing ribbon
    pilot3_flight_page.py  interactive page (optional, --page)
and a control-response chart (PNG). Sim and flight logs therefore look the
same and go through the same analysis scripts.

The physics lives in Aircraft.step(), shared by these batch runs and by the
live, gamepad-flown sim (fly.py).

Usage:
    python3 SimpleModel.py --mode 2
    python3 SimpleModel.py --mode 1 --time 8 --out doublet --page
    python3 fly.py                      # fly it live with a gamepad
"""

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

import SimpleDatums as datums
from SimpleControls import (
    SpeedController, RollAngleController,
    roll_impulse, pitch_impulse, yaw_impulse,
    roll_doublet, roll_step_cmd,
)
from SimpleActuators import Ruddervators

HERE = Path(__file__).resolve().parent


def normalize(v):
    norm = np.linalg.norm(v)
    return v if norm == 0 else v / norm


def rotation_from_wxyz(q):
    try:
        return R.from_quat(q, scalar_first=True)
    except TypeError:
        return R.from_quat([q[1], q[2], q[3], q[0]])


def quat_derivative_wxyz(q, omega_body):
    w, x, y, z = q
    p, q_rate, r = omega_body
    return 0.5 * np.array([
        -x * p - y * q_rate - z * r,
         w * p + y * r    - z * q_rate,
         w * q_rate + z * p - x * r,
         w * r + x * q_rate - y * p,
    ])


def lift_coefficient_alpha(alpha):
    alpha_0    = np.radians(datums.alpha_0_deg)
    alpha_stall = np.radians(datums.alpha_stall_deg)
    blend_width = np.radians(datums.stall_blend_deg)
    blend_start = alpha_stall - blend_width

    cl_linear = datums.Cl_alpha * (alpha - alpha_0)
    alpha_abs  = abs(alpha)

    if alpha_abs <= blend_start:
        return cl_linear
    elif alpha_abs >= alpha_stall:
        # Post-stall: smoothstep fall from Cl_max to Cl_post_stall, then hold.
        alpha_post = np.radians(datums.alpha_post_stall_deg)
        t = min(1.0, (alpha_abs - alpha_stall) / max(alpha_post - alpha_stall, 1e-9))
        weight = t * t * (3.0 - 2.0 * t)
        return np.sign(alpha) * (datums.Cl_max + weight * (datums.Cl_post_stall - datums.Cl_max))
    else:
        t      = (alpha_abs - blend_start) / blend_width
        weight = t * t * (3.0 - 2.0 * t)
        cl_peak = np.sign(alpha) * datums.Cl_max
        return cl_linear + weight * (cl_peak - cl_linear)


def wing_panels(v_body, omega):
    """Panel wing (datums.wing_model == "panels"): each half-wing is split into
    datums.panels_per_side equal-span panels, inner to outer. Each panel sees
    its own airflow: the body velocity plus omega x r at its flow station y_v,
    so yaw rate speeds the outer wing and slows the inner one, and roll rate
    changes each panel's alpha (most at the tips). Dihedral tilts each panel's
    normal, so sideslip changes alpha too. Each panel's alpha goes through the
    lift curve, so an outer panel can stall before the inner one; its lift
    (perpendicular to the in-plane local flow, so it tilts with the local
    alpha) acts at the panel's area centroid y_m. Past the stall the panel
    blends into a flat plate (CN90): its force turns to act across the panel,
    adding drag and the roll damping a stalled wing still has.
    Returns (force, moment) in body axes (N, N*m) and (cl_left, cl_right),
    each side's area-weighted mean."""
    gamma = math.radians(datums.Gamma_deg)
    sg, cg = math.sin(gamma), math.cos(gamma)
    x_hat = np.array([1.0, 0.0, 0.0])
    a_stall = math.radians(datums.alpha_stall_deg)
    a_plate = math.radians(datums.alpha_flatplate_deg)
    force, moment, cls = np.zeros(3), np.zeros(3), []
    for s in (-1.0, 1.0):                                   # left, right
        n_hat = np.array([0.0, s * sg, cg])                 # panel normal, body-down side
        cl_area, side_area = 0.0, 0.0
        for area, y_m, y_v in datums.panel_stations:        # inner to outer
            v_loc = v_body + np.cross(omega, [0.0, s * y_v, 0.0])
            u, w = float(v_loc @ x_hat), float(v_loc @ n_hat)   # in-plane flow (spanwise dropped)
            v2 = u * u + w * w
            side_area += area
            if v2 < 1e-9:
                continue
            a = math.atan2(w, u)
            cl = lift_coefficient_alpha(a)
            lift_dir = (w * x_hat - u * n_hat) / math.sqrt(v2)  # perpendicular to the flow, "up"
            t = min(1.0, max(0.0, (abs(a) - a_stall) / max(a_plate - a_stall, 1e-9)))
            if t > 0.0:                                     # deep stall: toward a flat plate
                wgt = t * t * (3.0 - 2.0 * t)
                cn = datums.CN90 * math.sin(a)
                drag_dir = -(u * x_hat + w * n_hat) / math.sqrt(v2)
                cl = (1.0 - wgt) * cl + wgt * cn * math.cos(a)
                f = 0.5 * datums.rho * v2 * area * (cl * lift_dir + wgt * cn * math.sin(a) * drag_dir)
            else:
                f = 0.5 * datums.rho * v2 * area * cl * lift_dir
            force += f
            moment += np.cross([0.0, s * y_m, 0.0], f)
            cl_area += cl * area
        cls.append(cl_area / side_area if side_area > 0.0 else 0.0)
    return force, moment, tuple(cls)


def propwash_dv(u, thrust):
    """Far-wake slipstream increment (m/s, along body x) for forward body
    speed u and thrust T, from actuator-disk momentum theory."""
    if thrust <= 0.0 or datums.wash_coverage <= 0.0:
        return 0.0
    disk = math.pi * (0.5 * datums.prop_diameter_m) ** 2
    u = max(u, 0.0)
    return math.sqrt(u * u + 2.0 * thrust / (datums.rho * disk)) - u


def tail_speed(v_body, thrust):
    """Equivalent airspeed at the ruddervators: free-stream dynamic pressure
    blended with the propwash-augmented local flow (v_body + dv * x_body)."""
    v = np.asarray(v_body, float)
    dv = propwash_dv(float(v[0]), thrust)
    v2_free = float(v @ v)
    v2_wash = (v[0] + dv) ** 2 + v[1] ** 2 + v[2] ** 2
    eta = datums.wash_coverage
    return math.sqrt((1.0 - eta) * v2_free + eta * v2_wash)


def pitch_trim_us(speed, thrust):
    """Constant pitch-slot command (rud_us, firmware units) that trims level
    flight at `speed` with `thrust`: the tail cancels Cm0, the Cm_alpha moment
    at the level-flight alpha, and the thrust-line moment. Used by the
    synthetic modes and as the live sim's default pitch trim."""
    q = 0.5 * datums.rho * speed ** 2
    cl_level = datums.mass * datums.g / (q * datums.wing_area)
    alpha = math.radians(datums.alpha_0_deg) + cl_level / datums.Cl_alpha
    m_aero = q * datums.wing_area * datums.MAC * (datums.Cm0 + datums.Cm_alpha * alpha)
    m_thrust = -thrust * math.cos(math.radians(datums.phi_T_deg)) * datums.h_T
    q_tail = 0.5 * datums.rho * tail_speed([speed, 0.0, 0.0], thrust) ** 2
    k = (q_tail * datums.tail_area * datums.tail_lift_slope * datums.tail_tau * datums.l_t
         * math.cos(math.radians(datums.tail_cant_deg)))          # N*m per rad of pitch deflection
    pitch_deg = math.degrees(-(m_aero + m_thrust) / k)
    # Ruddervators.effective: pitch = (d4 - d1)/2 = -rud_us * surface_max/halfspan
    return -pitch_deg * datums.servo_halfspan_us / datums.surface_max_deg


dt = 0.01    # 100 Hz physics; servos still sample on their 50 Hz PWM frame

# GPS reference for the blackbox lat/lon columns (any field works; the
# renderers convert back to metres east/north of the launch point).
LAT0, LON0 = 42.1462, -71.5140
M_PER_DEG_LAT = 111320.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))

# Blackbox-format log. The first columns match the real CSV, so the flight
# tools read sim runs unchanged; the rest are sim-only truth.
LOG_COLS = ["elapsed_s", "seq", "pitch_deg", "pitch_target_deg", "roll_deg", "roll_target_deg",
            "heading_deg", "ground_speed_mps", "baro_altitude_m", "pwm_s1_us", "pwm_s4_us",
            "pwm_s2_us", "gps_lat_deg", "gps_lon_deg",
            "roll_kp", "roll_kd",
            "elev_us", "rud_us", "d1_deg", "d4_deg", "roll_rate_dps", "yaw_rate_dps",
            "beta_deg", "alpha_deg", "airspeed_mps"]

class Aircraft:
    """Rigid-body state and one physics step (NED world: x north, y east,
    z down; body: x fwd, y right, z down). Controls are firmware mix units:
    elev_us (common slot, + = roll/yaw right), rud_us (pitch slot, + = nose
    down) and throttle (0..1)."""

    def __init__(self, altitude=30.0, speed=10.0, pitch_deg=None, roll_deg=0.0, heading_deg=0.0):
        self.launch_pitch_deg = datums.alpha_trim_deg if pitch_deg is None else pitch_deg
        self.pos = np.array([0.0, 0.0, -altitude])
        attitude = R.from_euler("ZYX", [math.radians(heading_deg),
                                        math.radians(self.launch_pitch_deg),
                                        math.radians(roll_deg)])
        x, y, z, w = attitude.as_quat()
        self.q = np.array([w, x, y, z])
        self.velocity = speed * normalize(attitude.apply([1.0, 0.0, 0.0]))
        self.omega = np.zeros(3)
        self.ruddervators = Ruddervators()
        self.t = 0.0
        self.crashed = False

    @property
    def attitude(self):
        return rotation_from_wxyz(self.q)

    def euler(self):
        """(yaw, pitch, roll) in radians, ZYX."""
        return self.attitude.as_euler("ZYX")

    def euler_rates(self):
        """(roll, pitch) Euler angle rates in rad/s, as the firmware's D terms use."""
        _, theta, phi = self.euler()
        p, q, r = self.omega
        phi_dot = p + math.tan(theta) * (q * math.sin(phi) + r * math.cos(phi))
        theta_dot = q * math.cos(phi) - r * math.sin(phi)
        return phi_dot, theta_dot

    def step(self, dt, elev_us, rud_us, throttle):
        """Advance by dt. Returns the pre-step aero state for logging/HUD."""
        t = self.t + dt
        attitude = self.attitude
        forward_vec = normalize(attitude.apply([1.0, 0.0, 0.0]))
        right_vec   = normalize(attitude.apply([0.0, 1.0, 0.0]))
        down_vec    = normalize(attitude.apply([0.0, 0.0, 1.0]))

        v_rel_body = attitude.apply(self.velocity, inverse=True)
        speed = float(np.linalg.norm(v_rel_body))
        if speed < 1e-6:
            self.crashed = True
            return None
        alpha = math.atan2(v_rel_body[2], v_rel_body[0])
        beta  = math.asin(float(np.clip(v_rel_body[1] / speed, -1.0, 1.0)))

        mass, rho, wing_area, b, MAC = datums.mass, datums.rho, datums.wing_area, datums.b, datums.MAC
        throttle = float(np.clip(throttle, 0.0, 1.0))
        thrust = datums.thrust * throttle
        thrust_accel = (thrust / mass) * forward_vec
        drag_vec = -normalize(self.velocity) * (datums.k_drag * speed ** 2) / mass
        omega = self.omega
        q_dyn = 0.5 * rho * speed ** 2
        b2V, c2V = b / (2.0 * speed), MAC / (2.0 * speed)
        if datums.wing_model == "panels":
            F_wing, M_wing, cl_panels = wing_panels(v_rel_body, omega)
            lift_vec = attitude.apply(F_wing) / mass
            cl = 0.5 * (cl_panels[0] + cl_panels[1])
        else:
            cl = lift_coefficient_alpha(alpha)
            lift_dir = normalize(np.cross(right_vec, normalize(self.velocity)))
            if np.linalg.norm(lift_dir) < 1e-6:
                lift_dir = -down_vec
            lift_vec = lift_dir * (0.5 * rho * speed ** 2 * wing_area * cl / mass)
            cl_panels = (cl, cl)
        net_accel = thrust_accel + drag_vec + lift_vec + np.array([0.0, 0.0, datums.g])

        # --- Aerodynamic moments ---
        # Roll due to sideslip from the side force acting Z_CP above the CG
        # (CY_beta * Z_CP / b). The side force itself is not applied as a
        # translational force (not modeled yet).
        Cl_beta_side = datums.CY_beta * datums.Z_CP / b
        M_roll  = q_dyn * wing_area * b * Cl_beta_side * beta
        M_yaw   = q_dyn * wing_area * b * (datums.Cn_beta * beta + datums.Cn_r * b2V * omega[2])
        if datums.wing_model == "panels":
            # Wing dihedral, roll damping, roll due to yaw rate and adverse
            # yaw from roll rate all come from the two panels.
            M_roll += M_wing[0]
            M_yaw  += M_wing[2]
        else:
            M_roll += q_dyn * wing_area * b * (datums.Cl_beta * beta + datums.Cl_p * b2V * omega[0]
                                               + datums.Cl_r * b2V * omega[2])
            M_yaw  += q_dyn * wing_area * b * datums.Cn_p * b2V * omega[0]
        M_pitch = q_dyn * wing_area * MAC * (datums.Cm0 + datums.Cm_alpha * alpha
                                             + datums.Cm_q * c2V * omega[1])
        # Thrust line h_T above the CG (axial component): nose-down moment.
        M_pitch -= thrust * math.cos(math.radians(datums.phi_T_deg)) * datums.h_T
        M_roll  += roll_impulse.update(t)
        M_pitch += pitch_impulse.update(t)
        M_yaw   += yaw_impulse.update(t)

        # --- Controls (firmware mix units, us) -> servos -> tail moments ---
        d1, d4 = self.ruddervators.update(t, dt, elev_us, rud_us)
        v_tail = tail_speed(v_rel_body, thrust)        # propwash on the tail
        c_roll, c_pitch, c_yaw = Ruddervators.moments(d1, d4, v_tail)
        M_roll += c_roll
        M_pitch += c_pitch
        M_yaw += c_yaw

        info = {"alpha": alpha, "beta": beta, "speed": speed, "d1": d1, "d4": d4,
                "cl_left": cl_panels[0], "cl_right": cl_panels[1],
                "thrust": thrust, "throttle": throttle, "tail_speed": v_tail}

        Ixx, Iyy, Izz = datums.Ixx, datums.Iyy, datums.Izz
        pdot = (M_roll  - (Izz - Iyy) * omega[1] * omega[2]) / Ixx
        qdot = (M_pitch - (Ixx - Izz) * omega[0] * omega[2]) / Iyy
        rdot = (M_yaw   - (Iyy - Ixx) * omega[0] * omega[1]) / Izz
        self.omega = omega + np.array([pdot, qdot, rdot]) * dt
        self.velocity = self.velocity + net_accel * dt
        self.pos = self.pos + self.velocity * dt
        self.q = normalize(self.q + quat_derivative_wxyz(self.q, self.omega) * dt)
        self.t = t
        if self.pos[2] >= 0.0:          # reached the ground
            self.crashed = True
        return info


def simulate(mode, total_time=20.0, log_hz=50.0, kp=None, kd=None, roll_schedule=None,
             elev_schedule=None, start_altitude=30.0, verbose=True,
             start_roll_deg=0.0, start_pitch_deg=None, start_heading_deg=0.0, init_speed=10.0):
    """Run the sim. mode: 1 open-loop doublet, 2 closed-loop roll requests,
    3 passive. Returns a list of rows matching LOG_COLS."""
    log_every = max(1, int(round(1.0 / (log_hz * dt))))
    ac = Aircraft(start_altitude, init_speed, start_pitch_deg, start_roll_deg, start_heading_deg)
    speed_controller = SpeedController()
    roll_controller  = RollAngleController(kp=kp, kd=kd)
    v_set = speed_controller.setpoint
    rud_trim = pitch_trim_us(v_set, datums.k_drag * v_set ** 2)   # level-flight thrust = drag

    log_rows = []
    step = 0
    speed = init_speed
    while ac.t < total_time - dt / 2 and not ac.crashed:
        t_next = ac.t + dt
        _, theta, phi = ac.euler()
        phi_dot, _ = ac.euler_rates()
        thrust = speed_controller.update(speed)
        throttle = speed_controller.throttle_fraction(thrust)
        roll_req = 0.0
        if mode == 1:
            elev_us = (elev_schedule or roll_doublet).update(t_next)
        elif mode == 2:
            roll_req = (roll_schedule or roll_step_cmd).update(t_next)
            elev_us = roll_controller.update(roll_req, math.degrees(phi), math.degrees(phi_dot))
        else:
            elev_us = 0.0
        rud_us = rud_trim
        pos, velocity, omega = ac.pos.copy(), ac.velocity.copy(), ac.omega.copy()
        info = ac.step(dt, elev_us, rud_us, throttle)
        if info is None:
            break
        speed = info["speed"]
        if step % log_every == 0:
            north, east, down = pos
            v_n, v_e = velocity[0], velocity[1]
            pulses = ac.ruddervators.pulses
            log_rows.append([
                round(ac.t, 4), step, math.degrees(theta), ac.launch_pitch_deg, math.degrees(phi), roll_req,
                math.degrees(math.atan2(v_e, v_n)) % 360.0, math.hypot(v_n, v_e), -down,
                pulses[0], pulses[1], 1000.0 + 1000.0 * throttle,
                LAT0 + north / M_PER_DEG_LAT, LON0 + east / M_PER_DEG_LON,
                roll_controller.kp, roll_controller.kd,
                elev_us, rud_us, info["d1"], info["d4"], math.degrees(phi_dot), math.degrees(omega[2]),
                math.degrees(info["beta"]), math.degrees(info["alpha"]), speed])
        step += 1
    if ac.crashed and verbose:
        print(f"ground contact at t = {ac.t:.2f} s")
    return log_rows


def main():
    # --------------------------
    # Run options
    # --------------------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", type=int, choices=(1, 2, 3),
                    help="1 open-loop roll doublet, 2 closed-loop roll steps, 3 passive")
    ap.add_argument("--time", type=float, default=20.0, help="simulated seconds")
    ap.add_argument("--out", default=None, help="output name prefix (default sim_mode<N>)")
    ap.add_argument("--log-hz", type=float, default=50.0, help="CSV sample rate")
    ap.add_argument("--model", default=str(HERE / "animation_aircraft.obj"), help="aircraft mesh for the GIF")
    ap.add_argument("--no-gif", action="store_true", help="skip the GIF render")
    ap.add_argument("--page", action="store_true", help="also build the interactive flight page")
    args = ap.parse_args()


    mode = args.mode
    if mode is None:
        print("Select run:")
        print("  1 - Open-loop roll doublet (actuator response, +/-100 us common)")
        print("  2 - Closed-loop roll steps (firmware roll law on true attitude)")
        print("  3 - Passive stability (disturbance impulses only)")
        mode = int(input("> "))
    out = args.out or f"sim_mode{mode}"


    log_rows = simulate(mode, args.time, args.log_hz)
    roll_controller = RollAngleController()

    # --------------------------
    # Outputs
    # --------------------------
    csv_path = f"{out}_blackbox.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLS)
        for r in log_rows:
            w.writerow([f"{x:.7f}" if isinstance(x, float) else x for x in r])
    print(f"wrote {csv_path} ({len(log_rows)} rows)")

    # Control-response chart, same palette as the flight tools
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = np.array(log_rows, dtype=float)
    col = {k: L[:, i] for i, k in enumerate(LOG_COLS)}
    ink, mute, red, blue, grey = "#10131a", "#5b6270", "#c1121f", "#0b4f8a", "#a3a8b0"
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    tt = col["elapsed_s"]
    ax[0].plot(tt, col["elev_us"], color=ink, lw=1.5, label="common cmd (elev)")
    ax[0].plot(tt, col["pwm_s1_us"] - 1500, color=red, lw=1, label="S1 - 1500")
    ax[0].plot(tt, col["pwm_s4_us"] - 1500, color=blue, lw=1, label="S4 - 1500")
    ax[0].set_ylabel("us")
    ax[1].plot(tt, col["d1_deg"], color=red, lw=1.2, label="S1 panel")
    ax[1].plot(tt, col["d4_deg"], color=blue, lw=1.2, label="S4 panel")
    ax[1].set_ylabel("surface deg")
    ax[2].plot(tt, col["roll_deg"], color=red, lw=1.8, label="roll")
    if mode == 2:
        ax[2].plot(tt, col["roll_target_deg"], color=mute, lw=1.2, ls=":", label="roll request")
    ax[2].set_ylabel("deg")
    ax2b = ax[2].twinx()
    ax2b.plot(tt, col["roll_rate_dps"], color=grey, lw=1, label="roll rate (right axis)")
    ax2b.set_ylabel("deg/s", color=mute)
    ax[3].plot(tt, col["yaw_rate_dps"], color=blue, lw=1.2, label="yaw rate (deg/s)")
    ax[3].plot(tt, col["beta_deg"], color=red, lw=1.2, label="sideslip (deg)")
    ax[3].set_xlabel("time (s)")
    for a in ax:
        a.grid(color="#e3e5ea", lw=0.8)
        a.legend(loc="upper right", fontsize=8, frameon=False)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax2b.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(f"Control response - mode {mode}, roll Kp {roll_controller.kp:g} / Kd {roll_controller.kd:g}, "
                 f"dihedral {datums.Gamma_deg:g} deg (eff. {datums.Gamma_eff_deg:g})", color=ink)
    fig.tight_layout()
    png_path = f"{out}_response.png"
    fig.savefig(png_path, dpi=110, facecolor="white")
    print(f"wrote {png_path}")

    if not args.no_gif:
        subprocess.run([sys.executable, str(HERE / "pilot3_flight_gif.py"), csv_path, args.model,
                        "-o", f"{out}.gif"], check=True)
    if args.page:
        subprocess.run([sys.executable, str(HERE / "pilot3_flight_page.py"),
                        f"{csv_path}:label=Sim mode {mode},note=SimpleModel run; dihedral {datums.Gamma_deg:g} deg (eff. {datums.Gamma_eff_deg:g})",
                        "-o", f"{out}_page.html", "--title", "SimpleModel run"], check=True)


if __name__ == "__main__":
    main()
