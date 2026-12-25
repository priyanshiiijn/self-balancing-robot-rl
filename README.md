# Self-balancing wheeled pendulum: PID vs PPO in simulation

A MuJoCo simulation of a two-wheeled inverted pendulum, a firmware-style PID controller, and a PPO
reinforcement-learning policy trained in randomized conditions. The trained network can be exported
to C for an STM32 (Nucleo-F446RE) and checked with a hardware-in-the-loop (HIL) protocol.

> **Status: simulation only.** All physical parameters in `wip_config.py` are placeholders for an
> assumed ~0.5 kg hobby-class robot. No real robot has been built or measured yet, so these results
> say nothing about real hardware until the parameters are replaced with measured values.

## Results (3 training seeds, 50 episodes per cell)

![PID vs PPO policy, 3 seeds](results/pid_vs_policy_3seeds.png)

PID is one deterministic controller, so it is drawn once. The policy is trained three times (seeds 0, 1, 2);
thin lines are single seeds, the thick line is their mean. The shaded band is the 95% Wilson interval of the
PID survival rate at n = 50. Pitch is RMS body tilt, speed error is RMS error of forward speed.

| Push | PID survive % | Policy survive % (mean, range) | PID pitch deg | Policy pitch deg (mean) | PID speed err m/s | Policy speed err m/s (mean) |
|---|---|---|---|---|---|---|
| 0 | 100.0 | 100.0 (100-100) | 2.24 | 1.22 | 0.086 | 0.101 |
| 2 | 100.0 | 100.0 (100-100) | 2.33 | 1.42 | 0.088 | 0.105 |
| 6 | 96.0 | 94.0 (90-96) | 2.88 | 2.46 | 0.117 | 0.133 |
| 8 | 78.0 | 76.7 (74-80) | 3.52 | 3.32 | 0.141 | 0.155 |
| 10 | 50.0 | 46.0 (42-52) | 3.85 | 3.79 | 0.146 | 0.154 |
| 15 | 26.0 | 24.0 (24-24) | 3.58 | 3.68 | 0.126 | 0.138 |

Full numbers: `results/seed_summary.csv`; raw per-seed tables: `results/seed0.csv`, `seed1.csv`, `seed2.csv`.

**Reading the results honestly**
- **Survival:** no clear difference. Policy survival differs from PID by between -8 and +2 points depending on seed,
  while the binomial standard error of the PID rate at n = 50 is about 6-7 points at pushes 8-10.
- **Body tilt:** the policy holds the body closer to upright at small pushes (mean RMS pitch 1.22 vs 2.24 deg with no push).
  From push 10 upwards both are about the same.
- **Speed tracking:** depends on the seed. Seeds 0 and 1 track slightly better than PID at low pushes; seed 2 has the
  lowest tilt but about twice PID's speed error (0.162 vs 0.086 m/s at push 0), i.e. it traded speed tracking for tilt.
- Pitch values include episodes that later fell, so compare within a row, not across rows.
- PID runs at 1 kHz and the policy at 200 Hz, as in the firmware design.
- Short summary: in simulation, RL gives smoother tilt control with similar push robustness; results vary by training seed.

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install numpy mujoco gymnasium stable-baselines3 matplotlib tensorboard
```

## Run

```
python evaluate.py --episodes 30                              # PID only
python train_ppo.py --timesteps 3000000 --seed 0              # about 70 min on a laptop CPU
python evaluate.py --policy ppo_wip_s0.zip --episodes 30      # PID vs policy
python export_policy.py ppo_wip_s0.zip --out export           # C code and policy.npz
python evaluate.py --policy export/policy.npz --episodes 30   # checks the exported network
python make_plots.py                                          # results_plot.png, results_table.md
```

## Hardware-in-the-loop on an STM32 Nucleo-F446RE

The simulation runs on the laptop; the control law runs on the board. `hil_host.py` sends the simulated sensor
values over the ST-LINK USB serial port (921600 baud, CRC-checked frames), the Nucleo computes the motor drive in C
and sends it back, and the simulation waits for each reply (lockstep, not real time). Firmware and CubeMX
notes are in `balancer_hil_firmware/`.

What this shows: a PID controller and the exported PPO network run correctly in closed loop on a Cortex-M4, with
measured compute time and memory. What it does not show: anything about a real robot (there is none yet), or
that the policy beats PID (see the 3-seed results above).

Test: seeds 1000-1004, push scale 1.0, randomized robot parameters, 10 s per episode, same seeds for the Python reference.

| | PID on board | PPO policy on board |
|---|---|---|
| Survival | 5/5 | 5/5 |
| Episodes with a different outcome than the Python reference | 0 | 0 |
| Non-zero status replies | 0 | 0 |
| Compute time per step (mean / p99 / max) | 3.95 / 4.97 / 5.39 us | 1654 / 1660 / 1664 us |
| Control period | 1 ms | 5 ms (200 Hz), so about 33% of the budget |

Memory (`arm-none-eabi-size`, CubeIDE Debug build with the policy): flash 41,296 B (7.9% of 512 KiB),
static RAM 2,736 B (2.1% of 128 KiB); stack and heap are not included.

Notes and limits
- Compute time is measured with the DWT cycle counter and converted with an assumed 180 MHz core clock.
  The build is the unmodified CubeIDE Debug configuration; no optimisation work was done.
- The round trip (about 17.7 ms per step) is dominated by USB serial latency and is not a control-loop number.
- Only 5 episodes at one push level were run on the board, which is enough to check correctness, not to compare controllers.
- The target's parser counts CRC resyncs (`rx_errors`, a few hundred to about 1,500 per run). Replies were never lost
  (0 retries) and results were not affected, but I have not found the cause yet.
- What went wrong first: in the first PID run all 5 episodes fell. `hil_diag.py` showed that the board's
  PID output matched Python to 1e-7, and the status histogram showed the watchdog (status 5) tripping mid-episode.
  Cause: an unsigned `HAL_GetTick() - last_rx_tick` that wrapped when the RX interrupt updated `last_rx_tick` between
  the two reads. Fixed with a signed comparison; the same run then gave 5/5 survival.

## Files

| File | Purpose |
|---|---|
| `wip_config.py` | Physical parameters (placeholders) and domain-randomization ranges |
| `wip_env.py` | MuJoCo Gymnasium environment |
| `pid_baseline.py` | Firmware-style PID controller |
| `train_ppo.py`, `export_policy.py`, `c_export.py`, `policy_np.py` | Training and export to C and NumPy |
| `evaluate.py`, `make_plots.py` | Comparison and plots |
| `hil_protocol.py`, `hil_host.py`, `hil_diag.py` | HIL protocol, host runner, and a step-by-step board vs Python check |
| `test_hil.py` | PC-only protocol tests (needs gcc and Linux/WSL) |
| `balancer_hil_firmware/` | C firmware core and STM32 glue (CubeMX settings in its README) |

## Limitations and next steps
- Replace the placeholder parameters with measured values from a real robot (system identification).
- Tune the reward (or train longer) so speed tracking is consistent across seeds.
- Find the cause of the `rx_errors` count on the board and test a Release (optimised) build for compute time.
- Compare simulated and real behaviour once hardware exists.
