"""Actuator chain for SimpleModel: firmware mix terms (us) -> servo pulses ->
surface deflections -> tail control moments.

Mirrors the Pilot_3 firmware mix (main.cpp):
    s1_off = -elev + rud        s4_off = -elev - rud
where `elev` is the common (roll/yaw) slot and `rud` the differential
(pitch) slot, after pitch subtrim. Flight-log sign conventions:
    common  term (S1+S4)/2 - 1500 = -elev : negative -> nose right (yaw right)
    pitch   term (S4-S1)/2        = -rud  : positive -> nose up
Direct roll from the panels' side-force height is deliberately ignored.
"""

import math
import numpy as np
import SimpleDatums as datums

if datums.surface_map not in ("bench", "linear"):
    raise ValueError(f"surface_map={datums.surface_map!r}: choose bench or linear")


def bench_panel(up_us):
    """3-point slew map for one panel: pulse offset toward full up, measured
    from 1500 us -> deflection from neutral, deg (+ = trailing edge up)."""
    u = up_us - datums.bench_neutral_us
    if u >= 0:
        return (datums.bench_up_deg - datums.bench_neutral_deg) * u / datums.bench_up_span_us
    return (datums.bench_neutral_deg - datums.bench_down_deg) * u / datums.bench_down_span_us


def bench_map(s1_us, s4_us):
    """Servo positions (us) -> panel deflections (d1, d4), deg, in the
    convention of Ruddervators.effective (pitch = (d4 - d1)/2)."""
    c = datums.servo_center_us
    return -bench_panel(c - s1_us), bench_panel(s4_us - c)


def pitch_deg_to_rud_us(pitch_deg):
    """Pitch-slot command (rud_us) giving `pitch_deg` effective pitch
    deflection through the active map, with no common. Both panels then sit
    at the same up-offset dif = (S4-S1)/2 = -rud_us."""
    if datums.surface_map == "linear":
        return -pitch_deg * datums.servo_halfspan_us / datums.surface_max_deg
    if pitch_deg >= 0:
        u = pitch_deg * datums.bench_up_span_us / (datums.bench_up_deg - datums.bench_neutral_deg)
    else:
        u = pitch_deg * datums.bench_down_span_us / (datums.bench_neutral_deg - datums.bench_down_deg)
    return -(datums.bench_neutral_us + u)


class Servo:
    """One servo: 50 Hz frame sample-and-hold -> slew limit -> first-order lag."""

    def __init__(self):
        self.pulse_us = datums.servo_center_us      # latched at the last frame edge
        self.target_deg = 0.0
        self.deflection_deg = 0.0
        self._next_frame = 0.0
        self._slewed = 0.0

    def command(self, t: float, pulse_us: float):
        # The PWM peripheral only picks up a new pulse width once per frame.
        if t >= self._next_frame:
            self.pulse_us = float(np.clip(pulse_us, datums.servo_min_us, datums.servo_max_us))
            self.target_deg = ((self.pulse_us - datums.servo_center_us)
                               / datums.servo_halfspan_us * datums.surface_max_deg)
            self._next_frame += datums.servo_frame_s
            if self._next_frame <= t:                   # first call / long gap
                self._next_frame = t + datums.servo_frame_s

    def step(self, dt: float) -> float:
        max_move = datums.servo_rate_dps * dt
        self._slewed += float(np.clip(self.target_deg - self._slewed, -max_move, max_move))
        a = dt / (datums.servo_tau_s + dt) if datums.servo_tau_s > 0 else 1.0
        self.deflection_deg += a * (self._slewed - self.deflection_deg)
        return self.deflection_deg


class Ruddervators:
    """Two canted panels driven by S1 and S4."""

    def __init__(self):
        self.s1 = Servo()
        self.s4 = Servo()
        self.pulses = (datums.servo_center_us, datums.servo_center_us)

    @staticmethod
    def mix(elev_us: float, rud_us: float):
        """Firmware mix terms -> (S1, S4) pulse widths."""
        s1 = datums.servo_center_us + (-elev_us + rud_us)
        s4 = datums.servo_center_us + (-elev_us - rud_us)
        return s1, s4

    def update(self, t: float, dt: float, elev_us: float, rud_us: float):
        """Firmware mix terms -> servos."""
        return self.update_pulses(t, dt, *self.mix(elev_us, rud_us))

    def update_pulses(self, t: float, dt: float, s1_us: float, s4_us: float):
        """Drive the servos with S1/S4 pulse widths directly (e.g. logged PWM)."""
        self.s1.command(t, s1_us)
        self.s4.command(t, s4_us)
        d1 = self.s1.step(dt)
        d4 = self.s4.step(dt)
        self.pulses = (self.s1.pulse_us, self.s4.pulse_us)
        if datums.surface_map == "bench":
            # The servo dynamics run in linear-map degrees; turn the servo
            # positions back into equivalent pulses and map each panel.
            to_us = datums.servo_halfspan_us / datums.surface_max_deg
            d1, d4 = bench_map(datums.servo_center_us + d1 * to_us,
                               datums.servo_center_us + d4 * to_us)
        return d1, d4

    @staticmethod
    def effective(d1_deg: float, d4_deg: float):
        """Panel deflections -> (pitch, yaw) effective deflections, deg.
        pitch > 0 nose up, yaw > 0 nose right (body z down)."""
        pitch = 0.5 * (d4_deg - d1_deg)
        yaw = -0.5 * (d1_deg + d4_deg)
        return pitch, yaw

    @staticmethod
    def moments(d1_deg: float, d4_deg: float, airspeed: float):
        """Control moments (N*m, body axes x fwd / y right / z down) from the
        panel deflections. Each panel's normal-force increment is
        q * S_panel * a_t * tau * delta; symmetric deflection adds the
        vertical components (pitch), antisymmetric the lateral ones (yaw).
        Direct roll (datums.tail_direct_roll): the yaw deflection's panel
        forces act at +-tail_cp_lateral_m and tail_cp_height_m above the CG,
        so they also roll the aircraft, against the yaw. Pitch deflection
        gives no net roll (its moments cancel side to side)."""
        pitch_deg, yaw_deg = Ruddervators.effective(d1_deg, d4_deg)
        q_dyn = 0.5 * datums.rho * airspeed ** 2
        cant = math.radians(datums.tail_cant_deg)
        k = q_dyn * datums.tail_area * datums.tail_lift_slope * datums.tail_tau * datums.l_t
        m_pitch = k * math.cos(cant) * math.radians(pitch_deg)
        m_yaw = k * math.sin(cant) * math.radians(yaw_deg)
        m_roll = 0.0
        if datums.tail_direct_roll:
            arm = (datums.tail_cp_lateral_m * math.cos(cant)
                   + datums.tail_cp_height_m * math.sin(cant))
            m_roll = -(k / datums.l_t) * arm * math.radians(yaw_deg)
        return m_roll, m_pitch, m_yaw
