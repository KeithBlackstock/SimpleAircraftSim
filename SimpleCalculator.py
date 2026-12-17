"""Stability-derivative calculator for SimpleModel — Y-tail aircraft.

Ported from Designer/LaunchLab/SimpleCalculator.py. Geometry goes in,
aerodynamic derivatives come out; SimpleDatums imports the results, so this
file is the single source for every derived aero number the sim uses.

Changes from the LaunchLab version:
  * SI inputs (m, m^2), matching SimpleDatums.
  * Wing and most other inputs are the original LaunchLab ones (the published
    table). Tail inputs marked [mesh] were updated 2026-12-16 from measurements
    of animation_aircraft.obj (CAD export); the published value is noted
    beside each. The sim's actuator model (SimpleActuators) uses this same tail.
  * The design has changed several times since these were published; treat
    every input as provisional until re-measured from the current CAD (STEP).
  * Flap effectiveness tau (thin-airfoil theory) lives here, next to the tail
    geometry it depends on.

Values marked [fit] were back-solved to reproduce the published table;
replace them with measured/CAD values when available.

Airframes: the inputs below describe Foamfly (the default). The Glass Box
preset (PRESETS["glassbox"]) overrides them with that airframe's values.
Select it with the SIM_AIRFRAME environment variable before anything imports
this module (replay_flight.py --airframe does this for you).

Usage:
    python SimpleCalculator.py                     # Foamfly table
    SIM_AIRFRAME=glassbox python SimpleCalculator.py
"""

import math
import os

rho = 1.225   # air density (kg/m^3, sea level)
g   = 9.81    # gravitational acceleration (m/s^2)

# ========== Inputs ==========
# Mass
mass = 0.155              # kg

# Wing
wing_area     = 0.0404    # m^2
MAC           = 0.0854    # m, mean aerodynamic chord
b             = 0.535     # m, wingspan
lambda_taper  = 1.0       # taper ratio
Lambda_LE_deg = 1.0       # leading-edge sweep (deg)                     [site: ~1]
e_span        = 0.934     # span efficiency                              [fit: Cl_alpha = 4.826]
Gamma_deg     = 2.0       # geometric dihedral (deg)
Gamma_eff_deg = 4.5       # effective dihedral incl. side force above the CG (deg)
Z_CP          = 0.035     # m, side-force centre of pressure above the CG
alpha_0_deg    = -5.239   # zero-lift AoA (deg), from airfoil polar
alpha_trim_deg = 3.0      # trim AoA (deg)
Cl_max         = 1.37     # max lift coefficient (from V_stall)
CG_frac        = 0.330    # CG as fraction of MAC                        [fit: SM = 8 %]
CG_from_root_le = None    # m, CG behind the root leading edge; if set, replaces
                          # CG_frac (the MAC sits y_mac*tan(sweep) behind the root)

# Tail (two canted ruddervator panels + single ventral fin)
l_t              = 0.180      # m, tail moment arm                        [mesh; published 0.205]
tail_panel_area  = 0.0050     # m^2, one panel (fixed + movable)         [mesh; published 0.00472 = 8 -> 3 cm trapezoid]
tail_span        = 0.0859     # m, one panel's length/span                [fit: a_v = 3.83]
tail_cant_deg    = 42.5       # panel cant from horizontal (deg)          [fit: k_yaw/k_pitch]
movable_fraction = 0.40       # actuated fraction of total panel area     [mesh; published 0.298]
ventral_area     = 10.0e-4    # m^2, ventral fin                          [mesh; published 13.3e-4]
nu               = 0.80       # tail efficiency (neutral point and Cm_q)

# Propulsion / pitch trim
thrust       = 1.177      # N, max thrust
h_T          = 0.017      # m, thrust line offset above CG
phi_T_deg    = 10.0       # motor tilt, nose-down (deg)
decalage_deg = 3.0        # tailplane incidence below wing datum (deg)
V_cruise     = 8.0        # m/s, trim evaluation speed

# Mass breakdown for the inertia estimate [est]. Positions are along the
# fuselage from the CG (+ forward), measured from the CAD meshes with the CG
# at CG_frac of the MAC; component masses are estimates. Whatever mass is not
# listed is spread uniformly along the fuselage as structure.
wing_mass        = 0.035      # kg, wing                                  [est]
tail_mass        = 0.008      # kg, tail panels + ventral + servos aft    [est]
point_masses = {              # name: (kg, m forward of CG)               [est]
    "battery":   (0.025, 0.080),
    "avionics":  (0.020, 0.040),
    "motor+prop": (0.015, -0.075),
}
fuselage_nose    = 0.153      # m, nose ahead of CG                       [FF mesh]
fuselage_tail    = 0.236      # m, tail end behind CG                     [FF mesh]
fuselage_width   = 0.050      # m, typical fuselage width                 [FF mesh]
tail_lateral_rms = 0.035      # m, rms spanwise distance of tail mass     [est]

# ========== Airframe presets ==========
# Each preset overrides the Foamfly inputs above. Inputs a preset leaves out
# are assumed similar to Foamfly (no datum analysis for that airframe yet).
PRESETS = {
    "foamfly": {},
    # Glass Box: 200 g, flies the Pilot-3 logs. Tail and span measured from
    # GB_OBJ.obj (Onshape export, 2026-12-16). Wing area is the user's
    # estimate: the CAD wing (spec vs hack wing) isn't a reliable basis
    # (CAD: 428 cm^2, MAC 8.74 cm). MAC = mean chord S/b.
    "glassbox": {
        "mass":             0.200,       # kg                                   [user]
        "wing_area":        0.050,       # m^2                                  [user estimate]
        "b":                0.497,       # m, wingspan                          [mesh]
        "MAC":              0.050 / 0.497,  # m, mean chord S/b
        # Planform trial values until measured (Foamfly's site values, taper ~1
        # and sweep ~1 deg, felt right in pitch; the CAD wing suggests ~3.1 deg
        # LE sweep and taper ~0.88).
        "lambda_taper":     0.9,         #                                      [user, trial]
        "Lambda_LE_deg":    2.0,         # deg                                  [user, trial]
        # CG 33.2 mm behind the root LE (user: about right, 2026-12-17); with
        # the sweep that is ~0.31 MAC, not 0.33.
        "CG_from_root_le":  0.0332,      # m                                    [user]
        "l_t":              0.192,       # m, CG (0.33 MAC) to panel 1/4-chord  [mesh]
        "tail_panel_area":  0.00634,     # m^2, one panel (39.2 fixed + 24.2 movable cm^2) [mesh]
        "tail_span":        0.1035,      # m, one panel's span                  [mesh]
        "tail_cant_deg":    42.5,        # deg (movable 42.5, fixed 44.1)       [mesh]
        "movable_fraction": 0.38,        # 2.5 cm movable chord                 [mesh]
        "ventral_area":     4.7e-4,      # m^2, below the boom                  [mesh]
        # Mesh: ~2.35 deg over the inner 90 % of the semispan, tips swept up
        # ~9.5 deg over the last ~2.5 cm; chord*y-weighted equivalent 3.5 deg.
        # Gamma_eff moves by the same +1.5 deg so the side-force term
        # (CY_beta * Z_CP / b) stays as assumed from Foamfly.
        "Gamma_deg":        3.5,         # deg, lift-weighted equivalent        [mesh]
        "Gamma_eff_deg":    6.0,         # deg, Foamfly's +2.5 side-force offset kept
        # Mass breakdown [est]; positions from GB_OBJ with CG at 0.33 MAC.
        "wing_mass":        0.045,
        "tail_mass":        0.010,
        "point_masses": {
            "battery":    (0.030, 0.080),
            "avionics":   (0.025, 0.040),
            "motor+prop": (0.020, -0.102),   # prop/motor ~10 cm behind the CG
        },
        "fuselage_nose":    0.164,
        "fuselage_tail":    0.244,
        "fuselage_width":   0.050,
    },
}
AIRFRAME = os.environ.get("SIM_AIRFRAME", "foamfly").strip().lower()
if AIRFRAME not in PRESETS:
    raise ValueError(f"SIM_AIRFRAME={AIRFRAME!r}: choose one of {', '.join(PRESETS)}")
globals().update(PRESETS[AIRFRAME])

# CG given from the root leading edge: the MAC's leading edge sits
# y_mac * tan(sweep) behind the root (y_mac for a linearly tapered wing).
y_mac = (b / 6) * (1 + 2 * lambda_taper) / (1 + lambda_taper)
x_mac_le = y_mac * math.tan(math.radians(Lambda_LE_deg))
if CG_from_root_le is not None:
    CG_frac = (CG_from_root_le - x_mac_le) / MAC

# ========== Mass properties (estimate) ==========
# Body axes x fwd / y right / z down. Wing: uniform along span and chord.
# Fuselage structure: uniform rod over its length. Tail and point masses on
# the centreline (tail mass also spread laterally by tail_lateral_rms).
# Planar-body approximation: Izz ~ Ixx + Iyy (vertical extents ignored).
_m_points = sum(m for m, _ in point_masses.values())
structure_mass = mass - wing_mass - tail_mass - _m_points
if structure_mass < 0:
    raise ValueError(f"{AIRFRAME}: component masses exceed total mass")
_L = fuselage_nose + fuselage_tail
_x_struct = 0.5 * (fuselage_nose - fuselage_tail)      # structure centre, + fwd
_Ixx_wing = wing_mass * b ** 2 / 12
Ixx = (_Ixx_wing
       + (structure_mass + _m_points) * fuselage_width ** 2 / 12
       + tail_mass * tail_lateral_rms ** 2)
Iyy = (wing_mass * MAC ** 2 / 12
       + structure_mass * (_L ** 2 / 12 + _x_struct ** 2)
       + sum(m * x ** 2 for m, x in point_masses.values())
       + tail_mass * l_t ** 2)
Izz = Ixx + Iyy

# ========== Wing ==========
AR = b ** 2 / wing_area

# ========== Tail geometry ==========
cant = math.radians(tail_cant_deg)
tail_area = 2 * tail_panel_area                                      # m^2, both panels
tail_surface_area = movable_fraction * tail_area                 # m^2, movable part
tail_area_horiz   = tail_area * math.cos(cant) ** 2              # horizontal projection
tail_area_vert    = tail_area * math.sin(cant) ** 2 + ventral_area  # vertical projection
AR_v              = (2 * tail_span) ** 2 / tail_area             # panels treated as one surface

V_H = (tail_area_horiz * l_t) / (wing_area * MAC)
C_V = (tail_area_vert  * l_t) / (wing_area * b)

# Flap effectiveness for a plain flap from the movable chord fraction
# (thin-airfoil theory): tau = 1 - (theta_f - sin theta_f)/pi,
# theta_f = acos(2*cf - 1). The actuated *area* fraction stands in for the
# chord fraction here. Real hinged surfaces with gaps typically reach ~80 %
# of this ideal.
_theta_f = math.acos(2.0 * movable_fraction - 1.0)
tail_tau = 1.0 - (_theta_f - math.sin(_theta_f)) / math.pi

# ========== Lift ==========
Cl_alpha = 2 * math.pi / (1 + 2 / (e_span * AR))
a_v      = 2 * math.pi * AR_v / (AR_v + 2)
a_t      = a_v                                          # same panels in pitch
CL_trim  = Cl_alpha * math.radians(alpha_trim_deg - alpha_0_deg)
V_stall  = math.sqrt(2 * mass * g / (rho * wing_area * Cl_max))

# ========== Longitudinal static ==========
d_eps_d_alpha = 2 * Cl_alpha / (math.pi * AR)           # downwash gradient
x_np = 0.30 + nu * V_H * (a_t / Cl_alpha) * (1 - d_eps_d_alpha)   # fraction of MAC
SM   = x_np - CG_frac
Cm_alpha = -Cl_alpha * SM

# ========== Lateral-directional ==========
Cn_beta = a_v * C_V
# Roll due to sideslip, split in two: wing dihedral (Cl_beta) and the side
# force acting Z_CP above the CG (CY_beta * Z_CP / b). Together they make the
# effective dihedral: Cl_alpha * Gamma_eff / 4 = |Cl_beta| + |CY_beta| * Z_CP / b.
Cl_beta = -Cl_alpha * math.radians(Gamma_deg) / 4
CY_beta = -(Cl_alpha * math.radians(Gamma_eff_deg) / 4 - abs(Cl_beta)) * b / Z_CP   # k = 4
Cl_p = -Cl_alpha * (1 + 3 * lambda_taper) / (12 * (1 + lambda_taper))
Cn_p = -CL_trim / 8
Cl_r =  CL_trim / 4
Cn_r = -2 * a_v * C_V * l_t / b                         # tail only

# ========== Pitch damping ==========
Cm_q = -2 * nu * a_t * V_H * l_t / MAC                  # tail only

# ========== Zero-alpha pitching moment (aero) ==========
# Cm0 = wing camber moment + tail incidence (decalage). Thin-airfoil
# parabolic camber: alpha_0 = -2m (rad), Cm_ac = -(pi/2) m, so the zero-lift
# angle sets the camber estimate [est]. The tail sits decalage_deg below the
# wing datum, so at zero wing alpha it carries a download -> nose-up moment.
# The thrust-line moment is throttle-dependent and applied in SimpleModel.
camber        = -math.radians(alpha_0_deg) / 2.0
Cm_ac         = -(math.pi / 2.0) * camber
Cm0_decalage  = nu * V_H * a_t * math.radians(decalage_deg)
Cm0           = Cm_ac + Cm0_decalage

# ========== Control power ==========
k_yaw   = rho * tail_surface_area * math.sin(cant) ** 2 * l_t
k_pitch = rho * tail_surface_area * math.cos(cant) ** 2 * l_t

# ========== Pitch trim (thrust moment) ==========
q_cruise    = 0.5 * rho * V_cruise ** 2
M_thrust    = thrust * math.cos(math.radians(phi_T_deg)) * h_T
L_tail      = M_thrust / l_t
alpha_t     = L_tail / (q_cruise * movable_fraction * tail_area_horiz * a_t)
delta_e_deg = math.degrees(alpha_t) - decalage_deg

# ========== Output ==========
SITE = {  # published values on keithblackstock.github.io, for comparison
    "AR": 7.09, "Cl_alpha": 4.826, "Cm_alpha": -0.386, "V_stall": 6.70,
    "C_V": 0.0535, "a_v": 3.83, "CY_beta": -0.805, "Cn_beta": 0.205,
    "Cl_beta": -0.042, "Cl_p": -0.804, "Cn_p": -0.087, "Cl_r": 0.174,
    "Cn_r": -0.157, "k_yaw": 3.23e-4, "k_pitch": 3.85e-4,
}


def main():
    results = [
        ("AR", AR, ""), ("Cl_alpha", Cl_alpha, "1/rad"), ("Cm_alpha", Cm_alpha, "1/rad"),
        ("V_stall", V_stall, "m/s"), ("C_V", C_V, ""), ("a_v", a_v, "1/rad"),
        ("CY_beta", CY_beta, "1/rad"), ("Cn_beta", Cn_beta, "1/rad"),
        ("Cl_beta", Cl_beta, "1/rad"), ("Cl_p", Cl_p, "1/rad"), ("Cn_p", Cn_p, "1/rad"),
        ("Cl_r", Cl_r, "1/rad"), ("Cn_r", Cn_r, "1/rad"),
        ("k_yaw", k_yaw, "kg"), ("k_pitch", k_pitch, "kg"),
    ]
    print(f"SimpleModel stability derivatives: {AIRFRAME}")
    print("-" * 50)
    if AIRFRAME != "foamfly":
        print("(the 'site' column is Foamfly's published table)")
    print(f"{'datum':<11}{'computed':>12}{'site':>12}{'change':>9}  unit")
    for name, val, unit in results:
        site = SITE[name]
        print(f"{name:<11}{val:>12.4g}{site:>12.4g}{(val / site - 1) * 100:>+8.0f}%  {unit}")

    print("\nNot on site")
    print(f"  Ixx / Iyy / Izz    = {Ixx:.3e} / {Iyy:.3e} / {Izz:.3e} kg m^2 (estimate; "
          f"structure {structure_mass * 1e3:.0f} g)")
    print(f"  k_x / k_y          = {math.sqrt(Ixx / mass) * 100:.1f} / {math.sqrt(Iyy / mass) * 100:.1f} cm "
          f"(radius of gyration)")
    print(f"  Cm0                = {Cm0:+.4f} (camber {Cm_ac:+.4f}, decalage {Cm0_decalage:+.4f}); "
          f"thrust line {h_T * 100:.1f} cm above CG, tilt {phi_T_deg:g} deg")
    print(f"  CL (trim)          = {CL_trim:.4f}")
    print(f"  Cm_q               = {Cm_q:.3f} 1/rad")
    print(f"  Cl_beta (total)    = {Cl_beta + CY_beta * Z_CP / b:.4f} 1/rad  (dihedral + side force)")
    print(f"  V_H                = {V_H:.4f}")
    print(f"  AR_v               = {AR_v:.3f}")
    print(f"  tail_tau           = {tail_tau:.3f}")
    print(f"  d_eps/d_alpha      = {d_eps_d_alpha:.3f}")
    print(f"  x_np / MAC         = {x_np:.4f}")
    print(f"  CG / MAC           = {CG_frac:.4f}"
          + (f"  ({CG_from_root_le * 1000:.1f} mm behind the root LE; MAC LE {x_mac_le * 1000:.1f} mm behind it)"
             if CG_from_root_le is not None else ""))
    print(f"  SM / MAC           = {SM:.4f}")
    print(f"  Tail area          = {tail_area * 1e4:.1f} cm^2 total, {tail_surface_area * 1e4:.1f} cm^2 movable")
    print(f"  Vertical projection= {tail_area_vert * 1e4:.1f} cm^2 (ventral {ventral_area * 1e4:.1f})")
    print(f"  Trim deflection    = {delta_e_deg:.2f} deg at {V_cruise:.0f} m/s (after decalage)")


if __name__ == "__main__":
    main()
