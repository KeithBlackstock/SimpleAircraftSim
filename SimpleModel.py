"""SimpleModel: Y-tail aircraft, rigid-body sim with the ruddervator actuator chain.

The physics lives in Aircraft.step(), driven by the live sim (fly.py).
"""

import importlib
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

import SimpleDatums as datums
from SimpleActuators import Ruddervators

_control_scheme = os.environ.get("SIM_CONTROL_SCHEME", "PD").strip().upper()
if _control_scheme not in ("PD", "PA"):
    raise ValueError(f"SIM_CONTROL_SCHEME={_control_scheme!r}: choose PD or PA")
_controls = importlib.import_module(f"Controls_{_control_scheme}")
roll_impulse = _controls.roll_impulse
pitch_impulse = _controls.pitch_impulse
yaw_impulse = _controls.yaw_impulse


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


# GPS reference for the blackbox lat/lon columns (any field works; the
# renderers convert back to metres east/north of the launch point).
LAT0, LON0 = 42.1462, -71.5140
M_PER_DEG_LAT = 111320.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))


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
        """(roll, pitch) Euler angle rates in rad/s, as the attitude laws use."""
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
