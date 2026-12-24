"""Export a trained SB3 PPO actor (2 hidden tanh layers) to C.

  python export_policy.py ppo_wip_s0.zip --out export/
Produces policy_weights.h, policy_infer.h/.c (copy into firmware Core/) and policy.npz
(for evaluate.py --policy export/policy.npz, to verify the exported network in simulation).
"""
import argparse
from stable_baselines3 import PPO
from c_export import write_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default="export")
    a = ap.parse_args()
    pol = PPO.load(a.model, device="cpu").policy
    mods = [m for m in pol.mlp_extractor.policy_net if hasattr(m, "weight")] + [pol.action_net]
    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in mods]
    write_c(a.out, layers)
    print("wrote", a.out, [w.shape for w, _ in layers])


if __name__ == "__main__":
    main()
