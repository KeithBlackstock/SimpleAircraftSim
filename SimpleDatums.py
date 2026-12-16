"""Physical parameters for SimpleModel — Y-tail aircraft."""

# --- Physical constants ---
rho = 1.225  # kg/m^3
g   = 9.81   # m/s^2

# --- Aircraft mass / inertia ---
# mass and inertias come from SimpleCalculator (per airframe). The inertias
# are a component-mass estimate, not measured; the old Foamfly datums were
# Ixx 4.76e-3, Iyy 3.13e-3, Izz 7.12e-3 kg·m² (likely a uniform-density CAD
# export, ~3x high in roll and yaw).

# --- Geometry and aero derivatives: computed in SimpleCalculator ---
# Edit geometry there, not here; these names are re-exported for the sim.
from SimpleCalculator import (                                   # noqa: E402
    AIRFRAME, mass, Ixx, Iyy, Izz, Z_CP, wing_area, b, MAC, AR, lambda_taper,
    Gamma_deg, Gamma_eff_deg, l_t,
    Cl_alpha, Cm_alpha, Cm_q, Cm0, alpha_0_deg,
    Cn_beta, Cn_r, Cl_p, Cn_p, Cl_r, C_V, a_v, CY_beta, Cl_beta,
    V_stall, alpha_trim_deg, Cl_max,
    k_yaw, k_pitch, thrust, h_T, phi_T_deg,
    tail_area, tail_surface_area, tail_cant_deg, tail_tau,
)
tail_lift_slope = a_v     # rad^-1 per panel (same AR basis as a_v)
Lambda_deg      = 1.0     # leading-edge sweep (deg, ~1); not used by the calculator

# --- Stall / drag (sim-only) ---
alpha_stall_deg = 15.0
stall_blend_deg = 10.0
k_drag          = 0.005   # lumped drag coefficient

# --- Actuators (servo chain) ---
servo_center_us     = 1500.0
servo_halfspan_us   = 500.0   # pulse offset for full throw
surface_max_deg     = 20.0    # notional +/- throw at +/-500 us
servo_frame_s       = 0.020   # 50 Hz PWM frame (firmware TIM2/TIM3)
servo_rate_dps      = 600.0   # slew limit, deg/s at the surface (micro servo, loaded)
servo_tau_s         = 0.015   # first-order settling after the slew limit
servo_min_us        = 1000.0
servo_max_us        = 2000.0
