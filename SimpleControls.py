"""Controllers and command inputs for SimpleModel — Y-tail aircraft.

Control commands are in firmware mix units (us offsets from 1500):
    elev_us : common slot  (roll via yaw; + = nose/roll right)
    rud_us  : differential slot (pitch; + = nose down, as in the firmware)
They go through SimpleActuators.Ruddervators, not straight to moments.
"""

import os

import numpy as np
import SimpleDatums as datums

SPEED_SETPOINT        = 12
SPEED_KP              = 10.0
MAX_THRUST            = datums.thrust

# Roll angle loop, same law as firmware attitude_level (soft-P + Euler-rate D).
# Defaults are the gains flown on Flight 23.
ROLL_KP          = 1.5    # us per deg (large-error slope)
ROLL_KD          = 0.15   # us per deg/s
ROLL_MAX_OUT_US  = 250.0
SOFT_CENTER_DEG  = 5.0


class SpeedController:
    def __init__(self):
        self.setpoint  = SPEED_SETPOINT
        self.Kp        = SPEED_KP
        self.max_thrust = MAX_THRUST

    def update(self, current_speed: float) -> float:
        error = self.setpoint - current_speed
        return float(np.clip(self.Kp * error, 0.0, self.max_thrust))

    def throttle_fraction(self, thrust: float) -> float:
        if self.max_thrust <= 0.0:
            return 0.0
        return float(np.clip(thrust / self.max_thrust, 0.0, 1.0))


class TorqueImpulse:
    """Disturbance torque (N*m) - kept for gust-response runs."""
    def __init__(self, torque: float, start: float, duration: float = 0.1):
        self.torque   = torque
        self.start    = start
        self.end      = start + duration

    def update(self, t: float) -> float:
        return self.torque if self.start <= t < self.end else 0.0


roll_impulse  = TorqueImpulse(torque=0.0, start=2.0, duration=0.25)
pitch_impulse = TorqueImpulse(torque=0.0, start=1.5, duration=0.2)
yaw_impulse   = TorqueImpulse(torque=0.0, start=2.0, duration=0.25)


class Doublet:
    """+amp for `width` s, then -amp for `width` s (us). A clean open-loop
    probe of the actuator -> airframe response."""
    def __init__(self, amplitude_us: float, start: float, width: float):
        self.amp, self.start, self.width = amplitude_us, start, width

    def update(self, t: float) -> float:
        if self.start <= t < self.start + self.width:
            return self.amp
        if self.start + self.width <= t < self.start + 2 * self.width:
            return -self.amp
        return 0.0


class StepSequence:
    """Piecewise-constant schedule: [(t0, value), (t1, value), ...]."""
    def __init__(self, points):
        self.points = sorted(points)

    def update(self, t: float) -> float:
        v = 0.0
        for t0, val in self.points:
            if t >= t0:
                v = val
        return v


def soft_p(kp: float, err_deg: float) -> float:
    mag = abs(err_deg)
    return kp * err_deg * mag / (mag + SOFT_CENTER_DEG)


class RollAngleController:
    """Firmware roll loop (attitude_level::roll_angle) on true attitude.
    roll_deg: right wing down +. Returns elev_us (common slot)."""
    def __init__(self, kp=None, kd=None, max_out=None, sign=1.0):
        # None -> module constants, read at construction (so they can be patched)
        self.kp = ROLL_KP if kp is None else kp
        self.kd = ROLL_KD if kd is None else kd
        self.max_out = ROLL_MAX_OUT_US if max_out is None else max_out
        self.sign = sign

    def update(self, request_deg: float, roll_deg: float, roll_rate_dps: float) -> float:
        out = -self.sign * (soft_p(self.kp, roll_deg - request_deg) + self.kd * roll_rate_dps)
        return float(np.clip(out, -self.max_out, self.max_out))


# Default test inputs
roll_doublet    = Doublet(amplitude_us=100.0, start=2.0, width=0.5)     # open loop
roll_step_cmd   = StepSequence([(2.0, 30.0), (6.0, 0.0), (10.0, -30.0), (14.0, 0.0)])


# ---------------------------------------------------------------------------
# Pilot-3 Stability Assist Mode (firmware attitude_level.hpp), for the live sim.
# Sticks arrive as firmware channel offsets in us (+-500): `elev` is the
# common slot (ch1, + = roll right), `rud` the differential slot (ch2,
# + = push = nose down; a pull drives it negative).
# ---------------------------------------------------------------------------
STICK_FULL_US = 500.0

# Preserve full roll FF when the stick opposes the bank, as in the firmware.
# Set SIM_ROLL_FF_UNWIND=0 to compare against the previous symmetric taper.
ROLL_FF_UNWIND = os.environ.get("SIM_ROLL_FF_UNWIND", "1").strip().lower() not in ("0", "false", "off")

# Firmware kDefaults (Pilot_3 HEAD 459628f), same field names.
LEVELER_DEFAULTS = {
    "pitch_kp": 3.0, "roll_kp": 1.5,        # us per deg
    "pitch_kd": 0.2, "roll_kd": 0.15,       # us per deg/s of Euler rate
    "pitch_ff": 0.3, "roll_ff": 0.2,        # normalized-stick fraction at level
    "pitch_sign": -1.0, "roll_sign": 1.0,
    "max_pitch_deg": 20.0, "max_roll_deg": 35.0,
    "deadband_us": 30.0, "max_output_us": 250.0,
    "trim_pitch_deg": 6.0,                  # angle held with centered sticks (+ = nose up)
    "trim_pitch_us": 50.0,                  # pitch subtrim after the loop, all modes (+ = nose up)
}


def stick_norm(c, stick_offset_us, reference_angle_deg):
    """Stick offset (us) -> [-1, 1]: deadband, then the soft-P-shaped expo."""
    mag = abs(stick_offset_us)
    if mag <= c["deadband_us"]:
        return 0.0
    n = min((mag - c["deadband_us"]) / (STICK_FULL_US - c["deadband_us"]), 1.0)
    soft = SOFT_CENTER_DEG / reference_angle_deg
    n = (1.0 + soft) * n * n / (n + soft)
    return -n if stick_offset_us < 0 else n


def feedforward(stick, angle_deg, max_angle_deg, ff, full_unwind):
    """FF in us for a normalized stick, real (SAM) or equivalent (PATH), tapered
    to zero at max_angle_deg; full_unwind skips the taper when it opposes the angle."""
    taper = float(np.clip(1.0 - abs(angle_deg) / max_angle_deg, 0.0, 1.0)) if max_angle_deg > 0 else 0.0
    if full_unwind and stick * angle_deg < 0.0:
        taper = 1.0
    return ff * stick * STICK_FULL_US * taper


def equivalent_stick(offset_deg, max_angle_deg, sign):
    """The stick position that would request offset_deg from trim."""
    return float(np.clip(sign * offset_deg / max_angle_deg, -1.0, 1.0)) if max_angle_deg > 0 else 0.0


def _track(c, stick_offset_us, angle_deg, rate_dps, max_angle_deg, sign, kp, kd, ff,
           trim_deg, reference_angle_deg, full_unwind_ff=False):
    stick = stick_norm(c, stick_offset_us, reference_angle_deg)
    request_deg = sign * stick * max_angle_deg + trim_deg
    out = (-sign * (soft_p(kp, angle_deg - request_deg) + kd * rate_dps)
           + feedforward(stick, angle_deg, max_angle_deg, ff, full_unwind_ff))
    return float(np.clip(out, -c["max_output_us"], c["max_output_us"])), request_deg


def sam(c, elev_stick_us, rud_stick_us, roll_deg, pitch_deg, roll_rate_dps, pitch_rate_dps):
    """One tick of Stability Assist Mode (SAM, CH6): sticks become roll/pitch
    angle requests (centered sticks: wings level, pitch at trim_pitch_deg), then
    pitch subtrim is applied, as in main.cpp. ROLL_FF_UNWIND selects the
    opposite-stick roll-FF behavior. Returns elev_us, rud_us and both targets."""
    rud, pitch_t = _track(c, rud_stick_us, pitch_deg, pitch_rate_dps, c["max_pitch_deg"],
                          c["pitch_sign"], c["pitch_kp"], c["pitch_kd"], c["pitch_ff"],
                          c["trim_pitch_deg"], LEVELER_DEFAULTS["max_pitch_deg"])
    elev, roll_t = _track(c, elev_stick_us, roll_deg, roll_rate_dps, c["max_roll_deg"],
                          c["roll_sign"], c["roll_kp"], c["roll_kd"], c["roll_ff"],
                          0.0, LEVELER_DEFAULTS["max_roll_deg"], full_unwind_ff=ROLL_FF_UNWIND)
    return elev, rud - c["trim_pitch_us"], roll_t, pitch_t


# ---------------------------------------------------------------------------
# PATH (path_mode.hpp) and Cruise (cruise_mode.hpp), firmware defaults
# (Pilot_3 00cc634). Positions are metres north/east instead of lat/lon.
# ---------------------------------------------------------------------------
PATH_DEFAULTS = {
    "k_path_p": 0.5,                        # bank deg per deg of heading error
    "k_path_d": 0.25,                       # bank deg per deg/s of heading rate
    "capture_radius_m": 10.0,               # horizontal distance that counts as reached
    "abort_deadband_us": 100.0,             # either stick past this hands back to SAM
    "tip_bank_deg": 45.0,                   # bank past this suspends PATH until level again
    "k_h": 0.5,                             # altitude error -> climb command, 1/s
    "climb_max_mps": 1.0, "descent_max_mps": 1.0,
}
PATH_MIN_GROUND_SPEED = 8.0                 # floor in the climb-angle conversion
CRUISE_DEFAULTS = {"kp_us_per_mps": 50.0, "min_throttle_us": 1300.0,
                   "max_throttle_us": 1900.0, "target_mps": 14.0}


class PathMode:
    """path_mode::step. A fresh engagement starts at the first waypoint and
    holds the altitude it engaged at; a stick abort latches until disengage()."""
    def __init__(self, waypoints):
        self.waypoints = list(waypoints)    # (north, east) in metres
        self.disengage()

    def disengage(self):
        self.engaged = self.aborted = self.tip = False
        self.leg, self.target_altitude = 0, 0.0

    @property
    def finished(self):
        return self.leg >= len(self.waypoints)

    def step(self, c, north, east, heading_deg, heading_rate_dps, roll_us, pitch_us, roll_deg, altitude, ground_speed):
        """(bank_deg, gamma_deg) while steering, None when plain SAM should fly."""
        if not self.engaged and not self.tip and not self.aborted:
            self.engaged, self.leg, self.target_altitude = True, 0, altitude
        if self.aborted or max(abs(roll_us), abs(pitch_us)) > c["abort_deadband_us"]:
            self.engaged, self.tip, self.aborted = False, False, True
            return None
        if c["tip_bank_deg"] > 0.0:
            self.tip = abs(roll_deg) > c["tip_bank_deg"]
            self.engaged = not self.tip
            if self.tip:
                return None
        climb = float(np.clip(c["k_h"] * (self.target_altitude - altitude),
                              -c["descent_max_mps"], c["climb_max_mps"]))
        gamma = float(np.degrees(np.arcsin(climb / max(ground_speed, PATH_MIN_GROUND_SPEED))))
        while not self.finished:
            dn, de = self.waypoints[self.leg][0] - north, self.waypoints[self.leg][1] - east
            if np.hypot(dn, de) > c["capture_radius_m"]:
                break
            self.leg += 1
        if self.finished:
            return 0.0, gamma               # wings level, hold altitude
        err = (float(np.degrees(np.arctan2(de, dn))) - heading_deg + 180.0) % 360.0 - 180.0
        return c["k_path_p"] * err - c["k_path_d"] * heading_rate_dps, gamma


def path_attitude(c, bank_deg, gamma_deg, roll_deg, pitch_deg, roll_rate_dps, pitch_rate_dps):
    """SAM's angle loops driven by PATH (roll_angle / pitch_angle), with
    feedforward from the equivalent stick and level pitch trim raised by 1/cos(roll). Returns as sam()."""
    lim = c["max_output_us"]
    roll_t = float(np.clip(bank_deg, -c["max_roll_deg"], c["max_roll_deg"]))
    pitch_t = c["trim_pitch_deg"] / float(np.clip(np.cos(np.radians(roll_deg)), 0.5, 1.0)) + gamma_deg
    elev = -c["roll_sign"] * (soft_p(c["roll_kp"], roll_deg - roll_t) + c["roll_kd"] * roll_rate_dps)
    elev += feedforward(equivalent_stick(roll_t, c["max_roll_deg"], c["roll_sign"]),
                        roll_deg, c["max_roll_deg"], c["roll_ff"], ROLL_FF_UNWIND)
    rud = -c["pitch_sign"] * (soft_p(c["pitch_kp"], pitch_deg - pitch_t) + c["pitch_kd"] * pitch_rate_dps)
    rud += feedforward(equivalent_stick(pitch_t - c["trim_pitch_deg"], c["max_pitch_deg"], c["pitch_sign"]),
                       pitch_deg, c["max_pitch_deg"], c["pitch_ff"], False)
    return (float(np.clip(elev, -lim, lim)), float(np.clip(rud, -lim, lim)) - c["trim_pitch_us"],
            roll_t, pitch_t)


def cruise_throttle(c, ground_speed):
    """Cruise speed hold on GPS ground speed, as a 0-1 throttle."""
    us = c["min_throttle_us"] + c["kp_us_per_mps"] * (c["target_mps"] - ground_speed)
    return (float(np.clip(us, c["min_throttle_us"], c["max_throttle_us"])) - 1000.0) / 1000.0
