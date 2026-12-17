# SimpleAircraftSim

Rigid-body simulation of a small Y-tail (canted ruddervator) aircraft. Fly it
live with a gamepad under the Pilot-3 firmware's Stability Assist Mode (SAM),
or run scripted batch tests that write Pilot-3-format blackbox CSVs.

## Files

| File | Role |
|---|---|
| `SimpleCalculator.py` | Geometry in, stability derivatives out. Single source for every derived aero value, the mass-property estimate and Cm0. Airframe presets: `foamfly` (default) and `glassbox`. |
| `SimpleDatums.py` | Re-exports the calculator's values plus sim-only constants (stall, drag, servo chain). |
| `SimpleActuators.py` | Firmware mix, servo model (50 Hz frame, slew limit, lag), tail control moments. |
| `SimpleControls.py` | Speed controller, firmware SAM port (stick expo, soft-P, Euler-rate D, feedforward, pitch subtrim), test inputs. |
| `SimpleModel.py` | 6-DOF sim: `Aircraft.step()` at 100 Hz, plus scripted modes 1-3. |
| `fly.py`, `fly.html` | Live flight: real-time physics server + Three.js page, gamepad via the browser's Gamepad API. The ruddervators animate about their hinge lines (STEP-measured for the Foamfly mesh, fitted from the mesh for Glass Box). The HUD's log button (L / Square) records a blackbox CSV to `logs/`: the firmware dashboard's columns plus sim-only truth, at 50 Hz. |
| `fit_lateral.py` | Lateral-derivative fitting against logs. |
| `pilot3_flight_page.py`, `pilot3_flight_gif.py` | Interactive page and GIF renderers shared with real flight logs. |
| `animation_aircraft.obj` | Foamfly mesh used by the GIF renderer. |
| `glassbox_aircraft.obj` | Glass Box mesh (Onshape export), the live sim's default. |
| `docs/yaw_to_roll_derivation.tex` | Derivation of how ruddervator yaw becomes roll, incl. the control-power (k_yaw, k_pitch) formulation. |

## Usage

```
python fly.py                                           # fly Glass Box live (opens the browser)
python fly.py --airframe foamfly --model animation_aircraft.obj --model-frame animation
python SimpleCalculator.py                              # Foamfly derivative table
SIM_AIRFRAME=glassbox python SimpleCalculator.py        # Glass Box
SIM_ROLL_FF_UNWIND=0 python fly.py                     # previous symmetric roll-FF taper
python SimpleModel.py --mode 2 --page                   # closed-loop roll steps
```

Rollout FF is on by default: roll FF ignores the attitude taper when the stick opposes
the measured bank. Same-side stick and centered-stick behavior are unchanged. Set
`SIM_ROLL_FF_UNWIND=0` to compare against the previous symmetric taper.

### Live controls (PS4 DualShock / standard gamepad, Mode 2)

| Input | Action |
|---|---|
| Right stick X / Y | Roll / pitch angle request (SAM; push = nose down) |
| D-pad up / down | Latching throttle (hold to adjust, release to keep setting) |
| Triangle | Camera: ground pilot / chase |
| Options | Reset (also 2 s after a crash) |

Keyboard fallback: arrows, W/S throttle, `[` `]` trim, C camera, R reset. Press a
gamepad button on the page once so the browser exposes the pad. Starts 10 m up
at 10 m/s, heading north. Needs `aiohttp`; the page loads Three.js from a CDN.

Pilot-3 logs are flown on **Glass Box**; Foamfly's preset matches the published
datum table.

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

Replaying flight 23 (since removed) matched observed pitch and mean speed
reasonably, but the sim rolled about 3x slower than the real aircraft. With
the propwash model, control power at the logged ~60% throttle rises about
1.5x, so the remaining deficit against that replay is roughly 2x, though on
the sticks the live sim now feels close to the real aircraft. Yaw-to-roll
signs are verified.
Geometry, inertia and dihedral changes each move roll by only tens of percent.
Open candidates: actual surface throw (to be measured), the panels' direct
roll moment, and weathervane stiffness. The propwash model is a calibrated
stand-in rather than a first-principles one: wash on the fixed tail would also
stiffen Cn_beta and Cn_r, which a fuller model would need to include. Inertias are component-mass estimates, not measurements.
