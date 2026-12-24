"""Compare the firmware-style PID with a trained policy under identical randomized robots,
pushes and speed commands.

  python evaluate.py                          # PID only
  python evaluate.py --policy ppo_wip.zip     # PID vs SB3 policy (needs torch)
  python evaluate.py --policy policy.npz      # PID vs exported policy (numpy only)
"""
import argparse, csv
import numpy as np
from wip_env import WipEnv
from pid_baseline import FirmwarePID
from policy_np import NumpyPolicy


def run_episode(env, controller, seed):
    obs, info = env.reset(seed=seed)
    controller.reset()
    P, E, U, fell = [], [], [], False
    while True:
        u = controller.act(obs, info)
        obs, _, term, trunc, info = env.step([u])
        P.append(info["pitch"]); E.append(info["v"] - info["v_cmd"]); U.append(abs(u))
        if term or trunc:
            fell = term
            break
    return dict(survived=not fell, t_end=env.t, rms_pitch_deg=np.degrees(np.sqrt(np.mean(np.square(P)))),
                rms_verr=float(np.sqrt(np.mean(np.square(E)))), mean_abs_u=float(np.mean(U)))


class PidController:
    def __init__(self):
        self.pid = FirmwarePID()
    def reset(self):
        self.pid.reset()
    def act(self, obs, info):
        m = info["meas"]
        return self.pid.act(m[0], m[1], m[2], info["v_cmd"])


class PolicyController:
    def __init__(self, path):
        if path.endswith(".npz"):
            self.fn = NumpyPolicy(path)
        else:
            from stable_baselines3 import PPO
            model = PPO.load(path, device="cpu")
            self.fn = lambda o: float(model.predict(o, deterministic=True)[0][0])
    def reset(self):
        pass
    def act(self, obs, info):
        return self.fn(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--pushes", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--csv", default="eval_results.csv")
    a = ap.parse_args()

    ctrls = [("PID", PidController(), 1000)]
    if a.policy:
        ctrls.append(("Policy", PolicyController(a.policy), 200))

    rows = []
    print(f"{'ctrl':8s} {'push':>5s} {'survive%':>9s} {'rms pitch(deg)':>15s} {'rms v err(m/s)':>15s}")
    for name, ctrl, hz in ctrls:
        for ps in a.pushes:
            env = WipEnv(randomize=not a.no_randomize, push_scale=ps, policy_hz=hz)
            res = [run_episode(env, ctrl, seed=1000 + k) for k in range(a.episodes)]
            surv = 100 * np.mean([r["survived"] for r in res])
            rp = np.mean([r["rms_pitch_deg"] for r in res]); rv = np.mean([r["rms_verr"] for r in res])
            print(f"{name:8s} {ps:5.1f} {surv:9.1f} {rp:15.2f} {rv:15.3f}")
            rows.append(dict(controller=name, push_scale=ps, survive_pct=surv, rms_pitch_deg=rp, rms_verr=rv))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("saved", a.csv)


if __name__ == "__main__":
    main()
