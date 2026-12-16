# SimpleAircraftSim

Rigid-body simulation of a small Y-tail (canted ruddervator) aircraft, built to
replay Pilot-3 blackbox logs: the logged servo and motor pulses (S1, S4, S2)
drive the virtual airframe, so simulated and observed flights can be compared
with the same tools.

## Files

| File | Role |
|---|---|
| `SimpleCalculator.py` | Geometry in, stability derivatives out. Single source for every derived aero value, the mass-property estimate and Cm0. Airframe presets: `foamfly` (default) and `glassbox`. |
| `SimpleDatums.py` | Re-exports the calculator's values plus sim-only constants (stall, drag, servo chain). |
| `SimpleActuators.py` | Firmware mix, servo model (50 Hz frame, slew limit, lag), tail control moments. |
| `SimpleControls.py` | Speed controller, firmware roll-angle law, test inputs. |
| `SimpleModel.py` | 6-DOF sim (200 Hz). Synthetic modes 1-3, or logged-PWM replay. |
| `replay_flight.py` | Replays a Pilot-3 blackbox CSV and renders observed vs simulated. |
| `fit_lateral.py` | Lateral-derivative fitting against logs. |
| `pilot3_flight_page.py`, `pilot3_flight_gif.py` | Interactive page and GIF renderers shared with real flight logs. |
| `animation_aircraft.obj` | Foamfly mesh used by the GIF renderer. |
| `docs/yaw_to_roll_derivation.tex` | Derivation of how ruddervator yaw becomes roll, incl. the control-power (k_yaw, k_pitch) formulation. |

## Usage

```
python SimpleCalculator.py                              # Foamfly derivative table
SIM_AIRFRAME=glassbox python SimpleCalculator.py        # Glass Box
python SimpleModel.py --mode 2 --page                   # closed-loop roll steps
python replay_flight.py pilot3_blackbox_23.csv --airframe glassbox
```

Pilot-3 logs are flown on **Glass Box**; Foamfly's preset matches the published
datum table.

## Status (2026-12-16)

The replay matches observed pitch and mean speed reasonably, but rolls about
3x slower than the real aircraft. Yaw-to-roll signs are verified. Geometry,
inertia and dihedral changes each move roll by only tens of percent. Open
candidates: actual surface throw (to be measured), propwash over the tail
(pusher), the panels' direct roll moment, and weathervane stiffness. Inertias
are component-mass estimates, not measurements.
