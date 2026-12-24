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

## Files

| File | Purpose |
|---|---|
| `wip_config.py` | Physical parameters (placeholders) and domain-randomization ranges |
| `wip_env.py` | MuJoCo Gymnasium environment |
| `pid_baseline.py` | Firmware-style PID controller |
| `train_ppo.py`, `export_policy.py`, `c_export.py`, `policy_np.py` | Training and export to C and NumPy |
| `evaluate.py`, `make_plots.py` | Comparison and plots |
| `hil_protocol.py`, `hil_host.py`, `test_hil.py` | HIL protocol and tests (needs gcc for the C tests) |

## Limitations and next steps
- Replace the placeholder parameters with measured values from a real robot (system identification).
- Tune the reward (or train longer) so speed tracking is consistent across seeds.
- Run the HIL loop on the Nucleo board (the board-side file has only had a syntax check so far).
- Compare simulated and real behaviour once hardware exists.
