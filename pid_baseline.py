"""Cascaded PID that mirrors firmware/balancer.c (1 kHz inner loop, 100 Hz velocity loop).

Gains below were tuned (grid search, randomized robots + pushes) FOR THE SIMULATED PLACEHOLDER ROBOT and will not transfer to hardware
until the model is identified; tune your real robot first, then copy those gains here.
"""
import numpy as np


class Pid:
    def __init__(self, kp, ki, kd, i_lim, out_lim):
        self.kp, self.ki, self.kd, self.i_lim, self.out_lim = kp, ki, kd, i_lim, out_lim
        self.i = 0.0

    def step(self, err, derr, dt):
        self.i = float(np.clip(self.i + self.ki * err * dt, -self.i_lim, self.i_lim))
        return float(np.clip(self.kp * err + self.i + self.kd * derr, -self.out_lim, self.out_lim))


class FirmwarePID:
    def __init__(self, ang=(10.0, 0.0, 0.5), vel=(0.6, 0.1, 0.0), deadzone=0.05,
                 tilt_target_max=0.15, dt=0.001):
        self.ang = Pid(*ang, i_lim=0.2, out_lim=1.0)
        self.vel = Pid(*vel, i_lim=tilt_target_max, out_lim=tilt_target_max)
        self.dz, self.dt, self.n, self.tilt_target = deadzone, dt, 0, 0.0

    def reset(self):
        self.ang.i = self.vel.i = 0.0
        self.n, self.tilt_target = 0, 0.0

    def act(self, pitch, rate, v, v_cmd):
        if self.n % 10 == 0:                              # 100 Hz outer loop
            self.tilt_target = self.vel.step(v_cmd - v, 0.0, 0.01)
        self.n += 1
        u = self.ang.step(pitch - self.tilt_target, rate, self.dt)
        if abs(u) > 0.001:
            u += np.copysign(self.dz, u)                  # dead-zone compensation
        return float(np.clip(u, -1.0, 1.0))
