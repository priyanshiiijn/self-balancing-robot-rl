"""Train a PPO balancing policy. Run in your venv (needs stable-baselines3 + torch).

  python train_ppo.py --timesteps 3000000 --n-envs 8 --seed 0
  tensorboard --logdir runs
Run 3-5 seeds (--seed 0..4) and report mean/variance.
"""
import argparse
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from wip_env import WipEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ppo_wip")
    a = ap.parse_args()

    env = make_vec_env(lambda: WipEnv(randomize=True, push_scale=1.5, policy_hz=200),
                       n_envs=a.n_envs, seed=a.seed, vec_env_cls=SubprocVecEnv)
    model = PPO(
        "MlpPolicy", env, seed=a.seed, device="cpu", verbose=1,
        n_steps=512, batch_size=2048, n_epochs=10, learning_rate=3e-4,
        gamma=0.995, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
        tensorboard_log="runs",
    )
    model.learn(total_timesteps=a.timesteps, tb_log_name=f"{a.out}_s{a.seed}")
    model.save(f"{a.out}_s{a.seed}")
    print("saved", f"{a.out}_s{a.seed}.zip")


if __name__ == "__main__":
    main()
