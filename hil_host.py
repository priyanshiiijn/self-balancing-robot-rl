"""Lockstep hardware-in-the-loop runner: MuJoCo simulates the robot, the Nucleo (or its PC build)
computes the motor drive. The simulation waits for each reply, so wall-clock speed does not matter.

  # real board (ST-LINK virtual COM port); run PID gains from pid_baseline.py on the target
  python hil_host.py --port COM5 --mode pid --episodes 20 --compare
  # real board, exported RL policy (compare against the numpy version of the same weights)
  python hil_host.py --port COM5 --mode policy --policy-npz export/policy.npz --episodes 20 --compare
  # no board: PC build of the same firmware core
  python hil_host.py --exe ../balancer_hil_firmware/pc/hil_pc --mode pid --compare
"""
import argparse
import csv
import numpy as np

from evaluate import run_episode, PidController, PolicyController
from hil_protocol import (HilLink, ProcessTransport, SerialTransport, MODE_PID, MODE_POLICY)
from pid_baseline import FirmwarePID
from wip_env import WipEnv


class HilController:
    """Drop-in controller for evaluate.run_episode(): the control law runs on the target."""

    def __init__(self, link, mode, unit_to_us):
        self.link, self.mode, self.k = link, mode, unit_to_us
        self.compute_us, self.bad_status, self.rx_errors = [], 0, 0
        self.status_hist, self.first_bad, self.step_i = {}, [], 0

    def reset(self):
        self.link.reset(self.mode)
        self.step_i, self.ep_bad = 0, False

    def act(self, obs, info):
        m = info["meas"]
        r = self.link.step(m[0], m[1], m[2], info["v_cmd"])
        if r.status:
            self.bad_status += 1
            self.status_hist[r.status] = self.status_hist.get(r.status, 0) + 1
            if not self.ep_bad:
                self.ep_bad = True
                self.first_bad.append((self.step_i, r.status, r.rx_errors))
        self.step_i += 1
        self.compute_us.append(r.cycles * self.k)
        self.rx_errors = r.rx_errors
        return r.u


def make_link(args):
    if args.exe:
        t = ProcessTransport(args.exe)
    else:
        t = SerialTransport(args.port, args.baud)
    return t, HilLink(t, timeout=args.timeout)


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port of the Nucleo, e.g. COM5 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--exe", help="PC build of the target instead of a serial port")
    ap.add_argument("--mode", choices=["pid", "policy"], default="pid")
    ap.add_argument("--policy-npz", help="policy.npz from export_policy.py (reference for --compare)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--push", type=float, default=1.0)
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--cpu-hz", type=float, default=180e6, help="Nucleo core clock (cycles -> us)")
    ap.add_argument("--timeout", type=float, default=0.5, help="per-reply timeout in seconds")
    ap.add_argument("--compare", action="store_true", help="also run the Python reference on the same seeds")
    ap.add_argument("--csv", default="hil_results.csv")
    a = ap.parse_args()
    if bool(a.port) == bool(a.exe):
        ap.error("give exactly one of --port or --exe")
    if a.compare and a.mode == "policy" and not a.policy_npz:
        ap.error("--compare in policy mode needs --policy-npz")

    transport, link = make_link(a)
    mode = MODE_PID if a.mode == "pid" else MODE_POLICY
    hz = 1000 if a.mode == "pid" else 200
    k = (1e6 / a.cpu_hz) if transport.unit == "cycles" else 1e-3        # -> microseconds
    if a.mode == "pid":
        link.apply_pid(FirmwarePID())            # same gains as the Python baseline

    env = WipEnv(randomize=not a.no_randomize, push_scale=a.push, policy_hz=hz)
    ctrl = HilController(link, mode, k)
    seeds = [1000 + i for i in range(a.episodes)]
    rows = []
    ref = None
    if a.compare:
        ref_ctrl = PidController() if a.mode == "pid" else PolicyController(a.policy_npz)
        ref_env = WipEnv(randomize=not a.no_randomize, push_scale=a.push, policy_hz=hz)
        ref = [run_episode(ref_env, ref_ctrl, s) for s in seeds]

    print(f"{'seed':>5s} {'target':>8s} {'t_end':>6s} {'rms pitch':>10s}" + ("   python ref" if ref else ""))
    for i, s in enumerate(seeds):
        r = run_episode(env, ctrl, s)
        rows.append(dict(seed=s, survived=r["survived"], t_end=r["t_end"],
                         rms_pitch_deg=r["rms_pitch_deg"], rms_verr=r["rms_verr"]))
        line = f"{s:5d} {'ok' if r['survived'] else 'FELL':>8s} {r['t_end']:6.2f} {r['rms_pitch_deg']:10.2f}"
        if ref:
            q = ref[i]
            line += f"   {'ok' if q['survived'] else 'FELL':>4s} {q['t_end']:6.2f}"
        print(line)

    surv = 100 * np.mean([r["survived"] for r in rows])
    print(f"\nTarget survival: {surv:.1f}%  ({a.episodes} episodes, push={a.push}, "
          f"{'nominal' if a.no_randomize else 'randomized'})")
    if ref:
        rs = 100 * np.mean([q["survived"] for q in ref])
        diff = sum(1 for r, q in zip(rows, ref) if r["survived"] != q["survived"])
        print(f"Python reference survival: {rs:.1f}%   episodes with a different outcome: {diff}")
    cu = ctrl.compute_us
    print(f"Target compute time per step [us]: mean {np.mean(cu):.2f}  p99 {pct(cu, 99):.2f}  max {np.max(cu):.2f}")
    rtt = np.array(link.rtt) * 1e3
    print(f"Round trip [ms]: mean {rtt.mean():.3f}  p99 {pct(rtt, 99):.3f}  max {rtt.max():.3f}"
          f"   (includes USB serial latency; not a control-loop number)")
    print("status histogram (bit 1 not armed, 2 bad arg, 4 watchdog, 8 non-finite):", ctrl.status_hist)
    print("first bad status per episode (step, status, rx_errors so far):", ctrl.first_bad)
    print(f"Retries: {link.retries_used}   target rx_errors: {ctrl.rx_errors}   "
          f"non-zero status replies: {ctrl.bad_status}")
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", a.csv)
    transport.close()


if __name__ == "__main__":
    main()
