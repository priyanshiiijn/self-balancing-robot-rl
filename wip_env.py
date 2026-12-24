"""Gymnasium environment: wheeled inverted pendulum in MuJoCo with domain randomization.

Observation (per frame, scaled by OBS_SCALE; n_frames frames stacked, newest first):
    [pitch_meas, pitch_rate_meas, wheel_speed_meas, previous_action, v_cmd]
Action: normalized motor drive u in [-1, 1] (same meaning as the firmware's `u`).
Conventions match the firmware: pitch > 0 = leaning forward, u > 0 = wheels roll forward.
"""
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from wip_config import WipConfig, build_xml

OBS_SCALE = np.array([0.35, 3.0, 0.5, 1.0, 0.5], dtype=np.float32)
FRAME_DIM = 5


class WipEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: WipConfig = None, randomize=True, push_scale=1.0,
                 n_frames=3, policy_hz=None):
        super().__init__()
        self.cfg = cfg or WipConfig()
        if policy_hz is not None:
            self.cfg.policy_hz = policy_hz
        c = self.cfg
        self.randomize, self.push_scale, self.n_frames = randomize, push_scale, n_frames

        self.model = mujoco.MjModel.from_xml_string(build_xml(c))
        self.data = mujoco.MjData(self.model)
        j = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.d_x = self.model.jnt_dofadr[j("slide_x")]
        self.d_w = self.model.jnt_dofadr[j("wheel_j")]
        self.d_p = self.model.jnt_dofadr[j("pitch")]
        self.q_p = self.model.jnt_qposadr[j("pitch")]
        self.b_ch = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self._nom_inertia = self.model.body_inertia[self.b_ch].copy()

        self.sub = max(1, round(1.0 / (c.policy_hz * c.physics_dt)))
        self.max_steps = int(c.episode_s * c.policy_hz)
        self.observation_space = spaces.Box(-np.inf, np.inf, (FRAME_DIM * n_frames,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    # ------------------------------------------------------------------ randomization
    def _sample_params(self, rng):
        c = self.cfg
        U = lambda lo_hi: rng.uniform(*lo_hi)
        if not self.randomize:
            return dict(m=c.chassis_mass, l=c.l_com, tau=c.tau_stall, wfree=c.omega_free,
                        arm=c.wheel_armature, batt=c.battery_frac, dz=c.deadzone,
                        delay=c.delay_ms, pn=c.pitch_noise, gn=c.gyro_noise, vn=c.speed_noise,
                        gbias=0.0, pbias=0.0)
        return dict(
            m=c.chassis_mass * U(c.r_chassis_mass), l=c.l_com * U(c.r_l_com),
            tau=c.tau_stall * U(c.r_tau_stall), wfree=c.omega_free * U(c.r_omega_free),
            arm=c.wheel_armature * U(c.r_armature), batt=U(c.r_battery),
            dz=U(c.r_deadzone), delay=int(rng.integers(c.r_delay_ms[0], c.r_delay_ms[1] + 1)),
            pn=U(c.r_pitch_noise), gn=U(c.r_gyro_noise), vn=U(c.r_speed_noise),
            gbias=rng.uniform(-c.r_gyro_bias, c.r_gyro_bias),
            pbias=rng.uniform(-c.r_pitch_bias, c.r_pitch_bias))

    def _apply_params(self, p):
        m = self.model
        ratio = p["m"] / self.cfg.chassis_mass
        m.body_mass[self.b_ch] = p["m"]
        m.body_inertia[self.b_ch] = self._nom_inertia * ratio
        m.body_ipos[self.b_ch, 2] = p["l"]
        m.dof_armature[self.d_w] = p["arm"]
        mujoco.mj_setConst(m, self.data)

    # ------------------------------------------------------------------ helpers
    def _state(self):
        d = self.data
        return d.qpos[self.q_p], d.qvel[self.d_p], d.qvel[self.d_x]

    def _apply_motor(self, u):
        p, d = self.p, self.data
        # input-side dead zone: nothing happens below |u| = dz
        a = abs(u)
        u_eff = 0.0 if a <= p["dz"] else np.sign(u) * (a - p["dz"]) / (1.0 - p["dz"])
        w_rel = d.qvel[self.d_w] - d.qvel[self.d_p]
        tau = p["tau"] * (u_eff * p["batt"] - w_rel / p["wfree"])
        d.qfrc_applied[self.d_w] = tau
        d.qfrc_applied[self.d_p] = -tau          # reaction torque on the chassis

    def _measure(self):
        p = self.p
        pitch, rate, v = self._hist[-1 - p["delay"]]
        r = self.np_random
        return (pitch + p["pbias"] + r.normal(0, p["pn"]),
                rate + p["gbias"] + r.normal(0, p["gn"]),
                v + r.normal(0, p["vn"]))

    def _v_cmd_at(self, t):
        i = np.searchsorted(self._cmd_t, t, side="right") - 1
        return self._cmd_v[max(i, 0)]

    def _frame(self, meas, u_prev, v_cmd):
        return np.array([meas[0], meas[1], meas[2], u_prev, v_cmd], np.float32) / OBS_SCALE

    def _obs(self):
        return np.concatenate(list(self._frames)).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Parameter / schedule draws come from their own RNG so that two controllers evaluated
        # with the same seed face the SAME robot, pushes and speed commands.
        rng = np.random.default_rng(seed if seed is not None else self.np_random.integers(2**31))
        self.p = self._sample_params(rng)
        mujoco.mj_resetData(self.model, self.data)
        self._apply_params(self.p)

        self.data.qpos[self.q_p] = rng.uniform(-0.05, 0.05)
        self.data.qvel[self.d_p] = rng.uniform(-0.1, 0.1)
        mujoco.mj_forward(self.model, self.data)

        T = self.cfg.episode_s
        n = int(T / 2.5) + 2
        self._cmd_t = np.concatenate([[0.0], np.cumsum(rng.uniform(1.5, 3.5, n))])
        vals = rng.uniform(-self.cfg.v_cmd_max, self.cfg.v_cmd_max, n + 1)
        vals[rng.random(n + 1) < 0.3] = 0.0
        vals[0] = 0.0
        self._cmd_v = vals
        k = max(1, int(2 * T / self.cfg.push_interval_s))
        self._push_t = np.sort(rng.uniform(0.5, T, rng.poisson(T / self.cfg.push_interval_s) + 0))
        self._push_a = rng.uniform(-1, 1, len(self._push_t)) * self.cfg.push_rate * self.push_scale
        self._push_i = 0

        self.t, self.steps, self.u = 0.0, 0, 0.0
        s = self._state()
        self._hist = deque([s] * 32, maxlen=32)
        meas = self._measure()
        f = self._frame(meas, 0.0, 0.0)
        self._frames = deque([f] * self.n_frames, maxlen=self.n_frames)
        return self._obs(), self._info(meas, 0.0)

    def _info(self, meas, v_cmd):
        pitch, rate, v = self._state()
        return {"pitch": float(pitch), "v": float(v), "v_cmd": float(v_cmd), "meas": meas}

    def step(self, action):
        c, d = self.cfg, self.data
        u_prev = self.u
        self.u = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))

        while self._push_i < len(self._push_t) and self._push_t[self._push_i] <= self.t:
            d.qvel[self.d_p] += self._push_a[self._push_i]
            self._push_i += 1

        for _ in range(self.sub):
            self._apply_motor(self.u)
            mujoco.mj_step(self.model, d)
            self._hist.append(self._state())
        self.t += self.sub * c.physics_dt
        self.steps += 1

        pitch, rate, v = self._state()
        v_cmd = self._v_cmd_at(self.t)
        meas = self._measure()
        self._frames.appendleft(self._frame(meas, self.u, v_cmd))

        fell = (not np.isfinite(pitch)) or abs(pitch) > c.tilt_limit
        e_p = (pitch / 0.3) ** 2
        e_v = ((v - v_cmd) / 0.3) ** 2
        reward = 1.0 - 0.5 * e_p - 0.5 * e_v - 0.01 * self.u ** 2 - 0.1 * (self.u - u_prev) ** 2
        if fell:
            reward -= 10.0
        truncated = (not fell) and self.steps >= self.max_steps
        return self._obs(), float(reward), bool(fell), bool(truncated), self._info(meas, v_cmd)
