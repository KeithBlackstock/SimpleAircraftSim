"""Physical parameters for SimpleModel — Y-tail aircraft."""

import os as _os

# --- Physical constants ---
rho = 1.225  # kg/m^3
g   = 9.81   # m/s^2

# --- Aircraft mass / inertia ---
# mass and inertias come from SimpleCalculator (per airframe). The inertias
# are a component-mass estimate, not measured; the site used to publish
# Ixx 4.76e-3, Iyy 3.13e-3, Izz 7.12e-3 kg·m² for Foamfly (removed 2026-12-20:
# Ixx exceeded m*b^2/12 = 3.70e-3, all the mass spread along the span).

# --- Geometry and aero derivatives: computed in SimpleCalculator ---
# Edit geometry there, not here; these names are re-exported for the sim.
from SimpleCalculator import (                                   # noqa: E402
    AIRFRAME, mass, Ixx, Iyy, Izz, Z_CP, wing_area, b, MAC, AR, lambda_taper, Lambda_LE_deg,
    Gamma_deg, Gamma_eff_deg, l_t,
    Cl_alpha, Cm_alpha, Cm_q, Cm0, alpha_0_deg,
    Cn_beta, Cn_r, Cl_p, Cn_p, Cl_r, C_V, a_v, CY_beta, Cl_beta,
    V_stall, alpha_trim_deg, Cl_max,
    k_yaw, k_pitch, thrust, h_T, phi_T_deg,
    tail_area, tail_surface_area, tail_cant_deg, tail_tau, decalage_deg, d_eps_d_alpha,
)
tail_lift_slope = a_v     # rad^-1 per panel (same AR basis as a_v)

# --- Stall / drag (sim-only) ---
# Lift curve: linear, smoothstep-blended into Cl_max over the last
# stall_blend_deg before alpha_stall, then a smoothstep fall to Cl_post_stall
# at alpha_post_stall_deg, held beyond. The falling slope is what lets one
# stalled panel keep dropping (wing drop). Cl_post_stall = Cl_max with
# stall_blend_deg = 10 restores the original flat-top curve (from LaunchLab).
alpha_stall_deg      = 12.0    # was 15: too much margin before stall entry; 10-12 is plausible at Re ~67k
stall_blend_deg      = 4.0     # was 10: kept the curve bending from 5 deg
Cl_post_stall        = 0.85    # assumed; typical thin-section post-stall plateau
alpha_post_stall_deg = 25.0
# Negative side (flow onto the top of the wing): a cambered wing makes less lift
# upside down, so it has its own limits and stall angle.
alpha_stall_neg_deg  = 15.0    # magnitude
Cl_min               = -0.8    # estimate, not measured
Cl_post_stall_neg    = -0.5    # assumed; same fraction of the peak as the positive side
# Deep stall: past alpha_stall each panel blends, by
# alpha_flatplate_deg, into a flat plate whose force acts across the panel,
# CN = CN90 * sin(alpha) (lift CN cos a, drag CN sin a). That cross-panel force
# is what damps roll once a wing is stalled; with lift alone it collapses at
# high alpha and a departure spins up freely. Below alpha_stall nothing changes.
# CN90 ~1.2 is the textbook value for a flat plate of this aspect ratio, ~2.0
# for 2D. Replaying the user's stall logs, 1.5 gave 4 snap rolls ~1 s apart
# and 2.0 one wing-over; 1.8 chosen by feel in the live sim (also the value
# that best matched the real logs' peak roll rates earlier). Lowered to 1.5
# for a harsher stall: less lift and roll damping past it, same stall onset.
# Lowered to 1.4 (2026-12-19, by feel) along with sharper 5 s gusts; 1.25 was
# tried and set back. Lowered to the textbook 1.2 (2026-12-23, user's choice).
# It shapes the stall once it happens, not its entry.
CN90                 = 1.2
alpha_flatplate_deg  = 30.0
k_drag          = 0.005   # lumped drag coefficient

# --- Wing model (sim-only) ---
# Left and right half-wings, each with its own local airflow
# (forward speed + omega x r, so yaw rate speeds the outer wing and slows the
# inner; roll rate and sideslip-through-dihedral change each panel's alpha),
# run through the lift curve. Stands in for the dihedral part of Cl_beta,
# Cl_p, Cl_r and Cn_p (SimpleCalculator still tabulates them), and follows the
# instantaneous CL, including stall.
# Each half-wing is split into panels_per_side equal-span panels (inner to
# outer), so the outer panels can stall before the inner ones. Each panel
# needs two spanwise stations for linear strip theory to come out exact for
# the planform (taper lambda, chord linear in span): its lift acts at its area
# centroid y_m = int(c y)/int(c) (sets Cl_beta), and its local flow is sampled
# at y_v = int(c y^2)/int(c y), so the rate terms go as y_m * y_v * area =
# int(c y^2) over the panel; summed over panels, as strips would.
# One panel per side, rectangular: y_m = b/4, y_v = b/3.
panels_per_side = 2


def _panel_stations(n, taper, span, area):
    """(area, y_m, y_v) of n equal-span panels on one half-wing, inner first."""
    k = 1.0 - taper                                  # chord c(eta) = c_root (1 - k eta)
    I0 = lambda e: e - k * e ** 2 / 2                # int c, int c eta, int c eta^2
    I1 = lambda e: e ** 2 / 2 - k * e ** 3 / 3
    I2 = lambda e: e ** 3 / 3 - k * e ** 4 / 4
    total, half_b, out = I0(1.0), span / 2, []
    for i in range(n):
        e0, e1 = i / n, (i + 1) / n
        a0, a1, a2 = I0(e1) - I0(e0), I1(e1) - I1(e0), I2(e1) - I2(e0)
        out.append((0.5 * area * a0 / total, half_b * a1 / a0, half_b * a2 / a1))
    return out


panel_stations = _panel_stations(panels_per_side, lambda_taper, b, wing_area)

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

# --- Ruddervator direct roll (sim-only) ---
# Each panel's normal force acts at its centre of pressure, out to the side
# and above/below the CG, so a yaw (common) deflection also rolls the
# aircraft, against the yaw (adverse) for an upright V. Per unit yaw moment,
# roll = -(y_cp cos(cant) - z_cp_down sin(cant)) / (l_t sin(cant)).
# The lateral offset dominates (vertical force components at +-y_cp) and is
# measured from the meshes (panel area centroids). The CG sits below the
# ruddervator ACs (user, 2026-12-17); heights here are from the meshes with
# the CG placed h_T below the prop centroid (thrust line): 1.7 cm for
# Foamfly, 2.0 cm for Glass Box. The
# render CG in fly.py's MODEL_FRAMES sits higher than that and is visual only.
tail_direct_roll = _os.environ.get("SIM_TAIL_ROLL", "1").strip() not in ("0", "false", "off")
_TAIL_CP = {   # (lateral offset of each panel's centroid, height above CG), m
    "foamfly":  (0.040, 0.006), # mesh centroid y 0.0403, ~0.6 cm above the CG
    "glassbox": (0.043, 0.016), # mesh centroid y 0.0430, ~1.6 cm above the CG
}
tail_cp_lateral_m, tail_cp_height_m = _TAIL_CP[AIRFRAME]

# --- Side force (sim-only) ---
# Sideways push from sideslip (CY_beta) and from the ruddervators' yaw
# deflection. Its roll and yaw moments are always on; this switches only the
# translational force (0 = previous behaviour).
side_force = _os.environ.get("SIM_SIDE_FORCE", "1").strip().lower() not in ("0", "false", "off")

# --- Actuators (servo chain) ---
servo_center_us     = 1500.0
servo_halfspan_us   = 500.0   # pulse offset for full throw
surface_max_deg     = 20.0    # notional +/- throw at +/-500 us
servo_frame_s       = 0.020   # 50 Hz PWM frame (firmware TIM2/TIM3)
servo_rate_dps      = 600.0   # slew limit, deg/s at the surface (micro servo, loaded)
servo_tau_s         = 0.015   # first-order settling after the slew limit
servo_min_us        = 1000.0
servo_max_us        = 2000.0

# --- Surface map (servo position -> effective deflection) ---
# "bench":  direct per-panel servo-offset -> deflection map for the rebuild.
#           Centered servos hold the panels straight along the stabilizer.
#           +205.6 us -> +5 deg and -190.8 us -> -15 deg, with linear
#           interpolation and extrapolation (+ = trailing edge up). Pitch (both
#           panels together) gets the +5/-15 deg asymmetry; yaw (one panel up,
#           one down) stays symmetric but also pitches the nose down (the
#           down-going panel moves 3x faster). The tagged flight 24/26 logs'
#           surface columns applied the map to the mix terms instead, so they
#           match only for pure pitch (within ~0.5-1 deg rms overall).
# "linear": the old map, surface_max_deg at +-servo_halfspan_us on each panel.
surface_map       = "bench"
bench_up_deflection_deg   = 5.0
bench_down_deflection_deg = 15.0     # magnitude; down-command offsets are negative
bench_up_span_us          = 205.6
bench_down_span_us        = 190.8
