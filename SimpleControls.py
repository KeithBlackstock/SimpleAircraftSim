"""Controllers and command inputs for SimpleModel — Y-tail aircraft.

Control commands are in firmware mix units (us offsets from 1500):
    elev_us : common slot  (roll via yaw; + = nose/roll right)
    rud_us  : differential slot (pitch; + = nose down, as in the firmware)
They go through SimpleActuators.Ruddervators, not straight to moments.
"""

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
