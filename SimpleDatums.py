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

# --- Wing model (sim-only) ---
# "panels": left and right half-wings, each with its own local airflow
# (forward speed + omega x r, so yaw rate speeds the outer wing and slows the
# inner; roll rate and sideslip-through-dihedral change each panel's alpha),
# run through the lift curve. Replaces the dihedral part of Cl_beta, Cl_p,
# Cl_r and Cn_p, and follows the instantaneous CL, including stall.
# "derivatives": the old linear lumped model (constants at alpha_trim).
import os as _os                                                 # noqa: E402
wing_model = _os.environ.get("SIM_WING_MODEL", "panels").strip().lower()
if wing_model not in ("panels", "derivatives"):
    raise ValueError(f"SIM_WING_MODEL={wing_model!r}: choose panels or derivatives")
# Two panels need two spanwise stations so linear strip theory comes out exact
# for the planform (taper lambda, chord linear in span): each panel's lift acts
# at the half-span area centroid y_m (sets Cl_beta), and its local flow is
# sampled at y_v = int(c y^2)/int(c y), so the rate terms go as y_m * y_v =
# int(c y^2)/int(c), as strips would. Rectangular: y_m = b/4, y_v = b/3.
panel_y_m = (b / 2) * (1 + 2 * lambda_taper) / (3 * (1 + lambda_taper))
panel_y_v = (b / 2) * (1 + 3 * lambda_taper) / (2 * (1 + 2 * lambda_taper))

# --- Propwash over the tail (crude, sim-only) ---
# Pusher prop just ahead of the ruddervators: actuator-disk momentum theory
# gives the fully developed slipstream increment v_w = sqrt(u^2 + 2T/(rho*A)) - u,
# added along body x to the local flow at the tail. Only the control moments
# see it; wash_coverage is the share of the tail panels' dynamic pressure that
# sits in the slipstream (0 turns the model off).
# Effective values, tuned by feel: the real prop is ~6.4 cm (Glass Box mesh),
# but this pair flies closest to the real aircraft.
prop_diameter_m = 0.127   # effective disk diameter
wash_coverage   = 0.5     # effective share of tail dynamic pressure in the wash

# --- Actuators (servo chain) ---
servo_center_us     = 1500.0
servo_halfspan_us   = 500.0   # pulse offset for full throw
surface_max_deg     = 20.0    # notional +/- throw at +/-500 us
servo_frame_s       = 0.020   # 50 Hz PWM frame (firmware TIM2/TIM3)
servo_rate_dps      = 600.0   # slew limit, deg/s at the surface (micro servo, loaded)
servo_tau_s         = 0.015   # first-order settling after the slew limit
servo_min_us        = 1000.0
servo_max_us        = 2000.0
