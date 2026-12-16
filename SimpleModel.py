"""SimpleModel — Y-tail aircraft, rigid-body sim with the ruddervator actuator chain.

Output uses the same scheme as the flight logs: the run is written as a
Pilot-3 blackbox CSV (plus a few sim-only columns), then rendered with the
same tools used for real flights:
    pilot3_flight_gif.py   3D GIF: aircraft model flying the track, fading wing ribbon
    pilot3_flight_page.py  interactive page (optional, --page)
and a control-response chart (PNG). Sim and flight logs therefore look the
same and go through the same analysis scripts.

Usage:
    python3 SimpleModel.py --mode 2
    python3 SimpleModel.py --mode 1 --time 8 --out doublet --page
    python3 replay_flight.py pilot3_blackbox_23.csv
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
        return np.sign(alpha) * datums.Cl_max
    else:
        t      = (alpha_abs - blend_start) / blend_width
        weight = t * t * (3.0 - 2.0 * t)
        cl_peak = np.sign(alpha) * datums.Cl_max
        return cl_linear + weight * (cl_peak - cl_linear)


def pitch_trim_us(speed, thrust):
    """Constant pitch-slot command (rud_us, firmware units) that trims level
    flight at `speed` with `thrust`: the tail cancels Cm0, the Cm_alpha moment
    at the level-flight alpha, and the thrust-line moment. Used by the
    synthetic modes (the replay uses the logged pulses instead)."""
    q = 0.5 * datums.rho * speed ** 2
    cl_level = datums.mass * datums.g / (q * datums.wing_area)
    alpha = math.radians(datums.alpha_0_deg) + cl_level / datums.Cl_alpha
    m_aero = q * datums.wing_area * datums.MAC * (datums.Cm0 + datums.Cm_alpha * alpha)
    m_thrust = -thrust * math.cos(math.radians(datums.phi_T_deg)) * datums.h_T
    k = (q * datums.tail_area * datums.tail_lift_slope * datums.tail_tau * datums.l_t
         * math.cos(math.radians(datums.tail_cant_deg)))          # N*m per rad of pitch deflection
    pitch_deg = math.degrees(-(m_aero + m_thrust) / k)
    # Ruddervators.effective: pitch = (d4 - d1)/2 = -rud_us * surface_max/halfspan
    return -pitch_deg * datums.servo_halfspan_us / datums.surface_max_deg


dt = 0.005   # 200 Hz, same as the firmware loop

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

def simulate(mode, total_time=20.0, log_hz=50.0, kp=None, kd=None, roll_schedule=None,
             elev_schedule=None, start_altitude=30.0, verbose=True, pwm_schedule=None,
             start_roll_deg=0.0, start_pitch_deg=None, start_heading_deg=0.0, init_speed=10.0):
    """Run the sim. mode: 1 open-loop doublet, 2 closed-loop roll requests,
    3 passive. Returns a list of rows matching LOG_COLS.

    pwm_schedule.update(t) may instead supply (S1, S4, S2) pulse widths in us;
    these override the synthetic control law and speed controller."""
    log_every   = max(1, int(round(1.0 / (log_hz * dt))))


    # --------------------------
    # Aircraft Initial State  (NED: x north, y east, z down)
    # --------------------------
    pos = np.array([0.0, 0.0, -start_altitude])

    launch_angle_deg = datums.alpha_trim_deg if start_pitch_deg is None else start_pitch_deg
    attitude = R.from_euler("ZYX", [math.radians(start_heading_deg),
                                    math.radians(launch_angle_deg),
                                    math.radians(start_roll_deg)])
    x, y, z, w = attitude.as_quat()
    q = np.array([w, x, y, z])

    forward_vec = normalize(attitude.apply([1.0, 0.0, 0.0]))
    velocity    = init_speed * forward_vec
    omega       = np.zeros(3)

    b            = datums.b
    MAC          = datums.MAC
    wing_area    = datums.wing_area
    mass         = datums.mass
    rho          = datums.rho
    k_drag       = datums.k_drag
    g_vector     = np.array([0, 0, datums.g])

    speed_controller = SpeedController()
    v_set = speed_controller.setpoint
    rud_trim = pitch_trim_us(v_set, k_drag * v_set ** 2)   # level-flight thrust = drag
    roll_controller  = RollAngleController(kp=kp, kd=kd)
    ruddervators     = Ruddervators()

    log_rows = []

    step = 0
    for t in np.arange(dt, total_time + dt / 2, dt):
        attitude    = rotation_from_wxyz(q)
        forward_vec = normalize(attitude.apply([1.0, 0.0, 0.0]))
        right_vec   = normalize(attitude.apply([0.0, 1.0, 0.0]))
        down_vec    = normalize(attitude.apply([0.0, 0.0, 1.0]))
        yaw_e, theta, phi = attitude.as_euler('ZYX')

        v_rel_body = attitude.apply(velocity, inverse=True)
        airspeed   = np.linalg.norm(v_rel_body)
        if airspeed < 1e-6:
            break
        alpha = np.arctan2(v_rel_body[2], v_rel_body[0])
        beta  = np.arcsin(np.clip(v_rel_body[1] / airspeed, -1.0, 1.0))
        speed = airspeed

        pwm = pwm_schedule.update(t) if pwm_schedule is not None else None
        if pwm is None:
            thrust = speed_controller.update(speed)
            throttle_us = 1000.0 + 1000.0 * speed_controller.throttle_fraction(thrust)
        else:
            throttle_fraction = float(np.clip(
                (pwm[2] - datums.servo_min_us) / (datums.servo_max_us - datums.servo_min_us), 0.0, 1.0))
            thrust = datums.thrust * throttle_fraction
            throttle_us = float(pwm[2])
        thrust_accel = (thrust / mass) * forward_vec

        drag_accel = (k_drag * speed**2) / mass
        drag_vec   = -normalize(velocity) * drag_accel

        cl        = lift_coefficient_alpha(alpha)
        lift_force = 0.5 * rho * speed**2 * wing_area * cl
        lift_dir  = normalize(np.cross(right_vec, normalize(velocity)))
        if np.linalg.norm(lift_dir) < 1e-6:
            lift_dir = -down_vec
        lift_vec  = lift_dir * (lift_force / mass)

        net_accel = thrust_accel + drag_vec + lift_vec + g_vector

        # --- Aerodynamic moments (nondimensional-derivative model) ---
        q_dyn = 0.5 * rho * speed**2
        b2V   = b   / (2.0 * speed)
        c2V   = MAC / (2.0 * speed)

        # Roll due to sideslip = wing dihedral (Cl_beta) + side force acting
        # Z_CP above the CG (CY_beta * Z_CP / b). The side force itself is
        # not applied as a translational force (not modeled yet).
        Cl_beta_total = datums.Cl_beta + datums.CY_beta * datums.Z_CP / b
        M_roll  = q_dyn * wing_area * b   * (Cl_beta_total * beta
                                              + datums.Cl_p * b2V * omega[0] + datums.Cl_r * b2V * omega[2])
        M_pitch = q_dyn * wing_area * MAC * (datums.Cm0 + datums.Cm_alpha * alpha
                                              + datums.Cm_q * c2V * omega[1])
        # Thrust line h_T above the CG (axial component): nose-down moment.
        M_pitch -= thrust * math.cos(math.radians(datums.phi_T_deg)) * datums.h_T
        M_yaw   = q_dyn * wing_area * b   * (datums.Cn_beta  * beta
                                              + datums.Cn_r * b2V * omega[2] + datums.Cn_p * b2V * omega[0])

        M_roll  += roll_impulse.update(t)
        M_pitch += pitch_impulse.update(t)
        M_yaw   += yaw_impulse.update(t)

        # --- Control commands (firmware mix units, us) -> actuators -> moments ---
        phi_dot = omega[0] + np.tan(theta) * (omega[1] * np.sin(phi) + omega[2] * np.cos(phi))
        roll_req = 0.0
        if pwm is not None:
            # Logged S1/S4 pulses drive the servos directly. elev/rud are
            # only derived for the log columns, not used for control.
            s1_us, s4_us = pwm[0], pwm[1]
            elev_us = datums.servo_center_us - (s1_us + s4_us) / 2.0
            rud_us = (s1_us - s4_us) / 2.0
            d1, d4 = ruddervators.update_pulses(t, dt, s1_us, s4_us)
        elif mode == 1:
            elev_us = (elev_schedule or roll_doublet).update(t)
            rud_us = rud_trim
        elif mode == 2:
            roll_req = (roll_schedule or roll_step_cmd).update(t)
            elev_us = roll_controller.update(roll_req, np.degrees(phi), np.degrees(phi_dot))
            rud_us = rud_trim
        else:
            elev_us = 0.0
            rud_us = rud_trim
        if pwm is None:
            d1, d4 = ruddervators.update(t, dt, elev_us, rud_us)
        c_roll, c_pitch, c_yaw = Ruddervators.moments(d1, d4, speed)
        M_roll  += c_roll
        M_pitch += c_pitch
        M_yaw   += c_yaw

        if step % log_every == 0:
            north, east, down = pos
            v_n, v_e = velocity[0], velocity[1]
            log_rows.append([
                round(t, 4), step, math.degrees(theta), launch_angle_deg, math.degrees(phi), roll_req,
                math.degrees(math.atan2(v_e, v_n)) % 360.0, math.hypot(v_n, v_e), -down,
                ruddervators.pulses[0], ruddervators.pulses[1],
                throttle_us,
                LAT0 + north / M_PER_DEG_LAT, LON0 + east / M_PER_DEG_LON,
                roll_controller.kp, roll_controller.kd,
                elev_us, rud_us, d1, d4, math.degrees(phi_dot), math.degrees(omega[2]),
                math.degrees(beta), math.degrees(alpha), speed])

        pdot  = (M_roll  - (datums.Izz - datums.Iyy) * omega[1] * omega[2]) / datums.Ixx
        qdot  = (M_pitch - (datums.Ixx - datums.Izz) * omega[0] * omega[2]) / datums.Iyy
        rdot  = (M_yaw   - (datums.Iyy - datums.Ixx) * omega[0] * omega[1]) / datums.Izz
        omega = omega + np.array([pdot, qdot, rdot]) * dt

        velocity = velocity + net_accel * dt
        pos      = pos + velocity * dt

        q = q + quat_derivative_wxyz(q, omega) * dt
        q = normalize(q)
        step += 1

        if pos[2] >= 0.0:          # reached the ground
            if verbose:
                print(f"ground contact at t = {t:.2f} s")
            break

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
