"""Numpy forward pass of an exported MLP policy (no torch needed). Mirrors the C code."""
import numpy as np


class NumpyPolicy:
    def __init__(self, npz_path):
        z = np.load(npz_path)
        n = len([k for k in z.files if k.startswith("W")])
        self.layers = [(z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(n)]

    def __call__(self, obs):
        h = np.asarray(obs, np.float32)
        for i, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return float(np.clip(h[0], -1.0, 1.0))
