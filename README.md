# SimpleAircraftSim

Rigid-body simulation of a small Y-tail (canted ruddervator) aircraft. Fly it
live with a gamepad under the Pilot-3 firmware's Stability Assist Mode (SAM)
or its direct mode.

## Files

| File | Role |
|---|---|
| `SimpleCalculator.py` | Geometry in, stability derivatives out. Single source for every derived aero value, the mass-property estimate and Cm0. Airframe presets: `foamfly` (default) and `glassbox`. |
| `SimpleDatums.py` | Re-exports the calculator's values plus sim-only constants (stall, drag, servo chain). |
| `SimpleActuators.py` | Firmware mix, servo model (50 Hz frame, slew limit, lag), tail control moments. |
| `Controls_PD.py` | Main-branch firmware SAM port (soft-P plus Euler-rate D), direct mode, PATH and Cruise ports, disturbance impulses. |
| `Controls_PA.py` | PA variant with linear P attenuated by Euler-rate magnitude. Stick shaping, feedforward, trim, PATH, Cruise and actuator calibration match PD. |
| `SimpleModel.py` | 6-DOF sim: `Aircraft.step()` at 100 Hz. |
| `fly.py`, `fly.html` | Live flight: real-time physics server + Three.js page, gamepad via the browser's Gamepad API. The ruddervators animate about their hinge lines (STEP-measured for the Foamfly mesh, fitted from the mesh for Glass Box). The HUD's log button (L / Square) records a blackbox CSV to `logs/`: the firmware dashboard's columns plus sim-only truth, at 50 Hz. `q_tail_pa` is the dynamic pressure at the tail, propwash included. `s1_aoa_deg`/`s4_aoa_deg` are the angles at which the air meets the fixed tail panels, without ruddervator deflection or propwash. |
| `fit_lateral.py` | Lateral-derivative fitting against logs. |
| `flight_page_gif.bat` | Builds the flight page and GIF from a log: double-click to choose a CSV, or drop one on it. Saves both next to the log. |
| `pilot3_flight_page.py`, `pilot3_flight_gif.py` | Interactive page and GIF renderers shared with real flight logs. |
| `animation_aircraft.obj` | Foamfly mesh used by the GIF renderer. |
| `glassbox_aircraft.obj` | Glass Box mesh (Onshape export), the live sim's default. |
| `docs/yaw_to_roll_derivation.tex` | Derivation of how ruddervator yaw becomes roll, incl. the control-power (k_yaw, k_pitch) formulation. |

## Usage

```
python fly.py --controls PD                             # Glass Box with soft-P + rate-D SAM
python fly.py --controls PA                             # Glass Box with rate-attenuated linear-P SAM
python fly.py --airframe foamfly --model animation_aircraft.obj --model-frame animation
python SimpleCalculator.py                              # Foamfly derivative table
SIM_AIRFRAME=glassbox python SimpleCalculator.py        # Glass Box
SIM_ROLL_FF_UNWIND=0 python fly.py                     # previous symmetric roll-FF taper
SIM_SIDE_FORCE=0 python fly.py                         # without the side-force push
```

The Desktop `Pilot3_sim.bat` launcher prompts for PD or PA before starting the live sim.
Both use the same pitch subtrim, feedforward, direct mode, PATH/Cruise logic and control-surface
calibration. Blackbox logs name the rate-gain columns `pitch_kd`/`roll_kd` for PD and
`pitch_ka`/`roll_ka` for PA.

Rollout FF is on by default: roll FF ignores the attitude taper when the stick opposes
the measured bank. Same-side stick and centered-stick behavior are unchanged. Set
`SIM_ROLL_FF_UNWIND=0` to compare against the previous symmetric taper.

### Wind

The HUD provides steady-wind, peak-gust and gust-period inputs, defaulting to 3.5 m/s,
7 m/s and 5 s. Wind starts off; the HUD button or `G` toggles it without resetting the aircraft,
and the settings survive resets. The wind blows from the north, a headwind
at the start heading and on the northbound mission, at
`wind_speed` plus a repeating gust. Each gust rises smoothly to `gust_speed` over the first third
of its period and falls back over the other two thirds, so the rise is twice as steep as the
fall (`GUST_RISE` in `SimpleModel.py`). Gusts only add to the steady
wind: at the defaults it swings between 3.5 and 10.5 m/s and never reverses. Aerodynamics use air-relative velocity; GPS, PATH and Cruise keep ground
velocity. Logs include the settings, enable state and instantaneous total wind.

### Side force

Sideslip (`CY_beta`) and ruddervator yaw deflection push the aircraft sideways, in still air and
in wind. `CY_beta` is an estimate, not a measurement. The push is on by
default; `SIM_SIDE_FORCE=0` removes it and leaves the roll and yaw moments as they were.

### Live controls (PS4 DualShock / standard gamepad, Mode 2)

Engage SAM on the ground before takeoff, then toggle it in or out as needed during flight.

| Input | Action |
|---|---|
| Right stick X / Y | Roll / pitch angle request (SAM; push = nose down) |
| Left stick X / Y | Orbit camera (moving it switches to orbit view; C returns to chase) |
| D-pad up / down | Latching throttle (hold to adjust, release to keep setting) |
| Circle | SAM / direct mode (also the HUD button) |
| Triangle | Fly mission on/off (also the HUD button) |
| Options | Reset (also 2 s after a crash) |

Keyboard fallback: arrows, W/S throttle, `[` `]` trim, R reset, X SAM/direct, M mission, L log,
G wind on/off, O orbit camera, C chase camera. In orbit view, use the left stick or drag to swing around the aircraft; the view
follows the aircraft. Press a gamepad button on the page once so the browser exposes the pad.
Starts 10 m up at 10 m/s, heading north. Needs `aiohttp`; the page loads Three.js from a CDN.

The field has 20 trees and 10 rocks as route landmarks, at fixed positions listed in
`TREES` and `ROCKS` in `fly.html`. They are visual only: the plane flies through them.

**Direct mode** is the firmware's CH6-low path: the sticks get SAM's deadband and expo, then
go straight to the mixer at up to +-500 us. There is no angle loop, so nothing levels the
aircraft. Pitch subtrim (50 us, nose up) applies in both modes; the trim keys adjust it
in direct mode and SAM's 6 degree trim angle in SAM. The sim starts in SAM, and a reset keeps
the mode. Switching to direct ends a mission, and starting a mission returns to SAM. Logs
leave the target columns blank in direct mode, as the firmware dashboard does.

**Fly mission** engages PATH and Cruise from the plane's current state and flies the three
translucent cylinders, a slalom set by `MISSION` in `fly.py`. Both are ports of the firmware
modes with its defaults, fed ideal GPS and baro at 10 Hz. As on the plane, PATH holds the
altitude it was engaged at (the cylinders are drawn at 15 m, with its 10 m capture radius), a
stick input past 100 us hands back to SAM while Cruise keeps the throttle, and after the
last waypoint it holds level. The button turns both off; a reset does too. PATH steering uses
`bank = k_path_p * heading_error - k_path_d * heading_rate`, with defaults 0.5 and 0.25.

Pilot-3 logs are flown on **Glass Box**; Foamfly's preset matches the published
datum table.

## Surface map

`surface_map = "bench"` (the default, set in `SimpleDatums.py`) maps each
panel's servo offset directly to control deflection. With S1 = S4 = 1500 us,
the panels are straight along the stabilizer at 0 deg. Per-panel up-command
offsets of +205.6 us and -190.8 us give +5 deg and -15 deg respectively;
the map interpolates linearly between those points and extrapolates past them.
Pitch therefore has +5 / -15 deg travel, while yaw (one panel up, one down) is
symmetric at about 0.05 deg/us and also pitches the nose down slightly. Set
`surface_map = "linear"` for the old 20 deg / 500 us map.

## Propwash (crude)

The pusher prop's slipstream adds a local velocity along body x at the tail,
from actuator-disk momentum theory: dv = sqrt(u^2 + 2T/(rho A)) - u. Only the
control moments see it; `wash_coverage` sets the share of tail dynamic
pressure inside the slipstream. `prop_diameter_m` (12.7 cm) and
`wash_coverage` (0.5) in `SimpleDatums.py` are effective values tuned by feel,
not the physical prop: the real one is ~6.4 cm, and a literal small-disk model
over-drives pitch. This pair makes the sim fly closest to the real Glass Box.
Set the coverage to 0 to disable. At 10 m/s it raises tail control power by
about 1.2x at 30% throttle, 1.5x at 60% and 1.8x at full throttle.

## Status (2026-12-17)

Mapping the control-surface deflection through the bench-measured 3-point
interpolation (see Surface map) reproduces the observed flight characteristics
of Glass Box:

- a constant need to pull up: with only +5 deg of up travel past neutral, trim
  eats most of the remaining up throw;
- underdamped tail-wagging: a lightly damped yaw-roll (Dutch roll) mode that
  SAM's corrections feed;
- anemic remaining throw for unwinding turns (slalom maneuvers).

Within this model, SAM appears to behave as intended. The results suggest two airframe changes:

1. **Trim acquisition**: more decalage via tail incidence, so level flight no
   longer sits near the end of the up travel.
2. **Yaw damping**: more fixed vertical area (e.g. a larger ventral fin) to
   raise Cn_r and settle the tail-wagging.

Earlier notes: replaying flight 4 (since removed) with the old linear map,
the sim rolled about 3x slower than the real aircraft; the propwash model and
the surface map close that gap. The propwash model is a calibrated stand-in
rather than a first-principles one: wash on the fixed tail would also stiffen
Cn_beta and Cn_r, which a fuller model would need to include. Inertias are
component-mass estimates, not measurements.
