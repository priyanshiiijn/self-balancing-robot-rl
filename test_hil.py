"""PC self-tests for the HIL stack: the SAME firmware core (hil_core.c) the Nucleo runs, compiled
for the PC and driven by the real host code. No board needed.   python test_hil.py
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from c_export import write_c
from evaluate import run_episode, PidController, PolicyController
from hil_host import HilController
from hil_protocol import (HilLink, ProcessTransport, FaultyTransport, crc16, pack_request, RespParser,
                          T_STEP, T_RESET, T_SET, MODE_PID, MODE_POLICY,
                          ST_NOT_ARMED, ST_BAD_ARG, ST_WATCHDOG, ST_NONFINITE)
from wip_env import WipEnv

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def build(fw_dir, exp_dir, out, policy=True):
    src = [os.path.join(fw_dir, "pc", "hil_pc_main.c"), os.path.join(fw_dir, "Core", "Src", "hil_core.c")]
    cmd = ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(fw_dir, "Core", "Inc")]
    if policy:
        cmd += ["-I" + exp_dir]
        src.append(os.path.join(exp_dir, "policy_infer.c"))
    else:
        cmd += ["-DHIL_ENABLE_POLICY=0"]
    r = subprocess.run(cmd + ["-o", out] + src + ["-lm"], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr)
    return r.returncode == 0


def new_link(exe, args=(), timeout=1.0, wrap=None):
    t = ProcessTransport(exe, list(args))
    if wrap:
        t = wrap(t)
    return t, HilLink(t, timeout=timeout)


def record(env, ctrl, seed):
    """Closed loop with a Python controller; returns [(pitch, rate, v, v_cmd, u)] per step."""
    obs, info = env.reset(seed=seed)
    ctrl.reset()
    rows = []
    while True:
        m = info["meas"]
        u = ctrl.act(obs, info)
        rows.append((m[0], m[1], m[2], info["v_cmd"], u))
        obs, _, term, trunc, info = env.step([u])
        if term or trunc:
            return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw-dir", default=os.path.join(here, "..", "balancer_hil_firmware"))
    ap.add_argument("--episodes", type=int, default=6)
    a = ap.parse_args()
    fw = os.path.abspath(a.fw_dir)
    tmp = tempfile.mkdtemp(prefix="hil_test_")

    # ---- random-weight policy (exercises the pipeline; it is NOT a trained policy) ----
    rng = np.random.default_rng(0)
    layers = [(rng.normal(0, .4, (64, 15)).astype(np.float32), rng.normal(0, .1, 64).astype(np.float32)),
              (rng.normal(0, .2, (64, 64)).astype(np.float32), rng.normal(0, .1, 64).astype(np.float32)),
              (rng.normal(0, .5, (1, 64)).astype(np.float32), rng.normal(0, .1, 1).astype(np.float32))]
    exp = os.path.join(tmp, "export")
    write_c(exp, layers)
    npz = os.path.join(exp, "policy.npz")
    exe, exe_pid = os.path.join(tmp, "hil_pc"), os.path.join(tmp, "hil_pc_pid")
    ok = build(fw, exp, exe, True) and build(fw, exp, exe_pid, False)
    check("firmware core compiles warning-free (-Wall -Wextra -Werror), with and without policy", ok)
    if not ok:
        sys.exit(1)

    check("CRC16 check value (0x29B1)", crc16(b"123456789") == 0x29B1)

    # ---- handshake and input validation ----
    t, link = new_link(exe)
    r = link.step(0.0, 0.0, 0.0, 0.0)
    check("STEP before RESET is refused (NOT_ARMED, u = 0)", r.status & ST_NOT_ARMED and r.u == 0.0)
    r = link._txrx(T_RESET, 7)
    check("RESET with an invalid mode is rejected (BAD_ARG)", bool(r.status & ST_BAD_ARG))
    r = link._txrx(T_SET, 99, (1.0, 0, 0, 0))
    check("SET with an unknown parameter id is rejected (BAD_ARG)", bool(r.status & ST_BAD_ARG))
    link.reset(MODE_PID)
    r = link.step(float("nan"), 0.0, 0.0, 0.0)
    check("non-finite input gives u = 0 and NONFINITE flag", bool(r.status & ST_NONFINITE) and r.u == 0.0)
    for name, val in [("ang_kp", 2.0), ("ang_ki", 0.0), ("ang_kd", 0.0), ("vel_kp", 0.0), ("vel_ki", 0.0),
                      ("vel_kd", 0.0), ("deadzone", 0.0)]:
        link.set_param(name, val)
    link.reset(MODE_PID)
    r = link.step(0.1, 0.0, 0.0, 0.0)
    check("runtime gains apply (kp = 2, pitch = 0.1 rad gives u = 0.2)", abs(r.u - 0.2) < 1e-6, f"u = {r.u:.7f}")
    t.close()

    t, link = new_link(exe_pid)
    r = link._txrx(T_RESET, MODE_POLICY)
    check("PID-only build rejects policy mode", bool(r.status & ST_BAD_ARG))
    t.close()

    # ---- garbage / resync ----
    t, link = new_link(exe)
    link.reset(MODE_PID)
    t.write(os.urandom(100) + b"\xA5\xA5\xA5\x5A" + os.urandom(7))
    r = link.step(0.02, 0.0, 0.0, 0.0)
    check("parser resyncs after random garbage bytes", r.status == 0)
    t.close()

    # ---- replay: same raw sensor stream through Python and through the target ----
    env_pid = WipEnv(randomize=True, push_scale=1.0, policy_hz=1000)
    env_pol = WipEnv(randomize=True, push_scale=1.0, policy_hz=200)
    for label, env, ctrl, mode in [("PID", env_pid, PidController(), MODE_PID),
                                   ("policy", env_pol, PolicyController(npz), MODE_POLICY)]:
        worst, n = 0.0, 0
        t, link = new_link(exe)
        if mode == MODE_PID:
            from pid_baseline import FirmwarePID
            link.apply_pid(FirmwarePID())
        for seed in (1000, 1001, 1002):
            rows = record(env, ctrl, seed)
            link.reset(mode)
            for (p, q, v, vc, u_py) in rows:
                u_t = link.step(p, q, v, vc).u
                worst = max(worst, abs(u_t - u_py))
                n += 1
        t.close()
        check(f"replay {label}: target output equals Python output on {n} recorded steps",
              worst < 1e-4, f"max |du| = {worst:.2e}")

    # ---- closed loop: target in the loop vs the pure-Python controller, same seeds ----
    for label, env, ref_ctrl, mode in [("PID", env_pid, PidController(), MODE_PID),
                                       ("policy (random weights)", env_pol, PolicyController(npz), MODE_POLICY)]:
        t, link = new_link(exe)
        if mode == MODE_PID:
            from pid_baseline import FirmwarePID
            link.apply_pid(FirmwarePID())
        hc = HilController(link, mode, 1e-3)
        seeds = [1000 + i for i in range(a.episodes)]
        ref = [run_episode(env, ref_ctrl, s) for s in seeds]
        got = [run_episode(env, hc, s) for s in seeds]
        t.close()
        same = all(r["survived"] == g["survived"] and abs(r["t_end"] - g["t_end"]) < 0.02 for r, g in zip(ref, got))
        dp = max(abs(r["rms_pitch_deg"] - g["rms_pitch_deg"]) for r, g in zip(ref, got))
        check(f"closed loop {label}: same outcome and fall time on {len(seeds)} seeds", same,
              f"survived {sum(g['survived'] for g in got)}/{len(seeds)}, max rms-pitch diff {dp:.3f} deg")

    # ---- duplicate (retry) requests must not step the controller twice ----
    ta, la = new_link(exe_pid)
    tb, lb = new_link(exe_pid)
    la.reset(MODE_PID); lb.reset(MODE_PID)
    rows = record(env_pid, PidController(), 1000)[:400]
    worst = 0.0
    for i, (p, q, v, vc, _) in enumerate(rows):
        ua = la.step(p, q, v, vc).u
        if i % 7 == 0:                                    # replay the identical request bytes
            ta.write(pack_request(T_STEP, 0, la.seq, p, q, v, vc))
            time.sleep(0.001)
            dup = la.parser.feed(ta.read_some(0.5))
            if not dup or abs(dup[-1].u - ua) > 0:
                worst = 1.0
        ub = lb.step(p, q, v, vc).u
        worst = max(worst, abs(ua - ub))
    ta.close(); tb.close()
    check("duplicate request replays the cached reply and does not re-step the controller", worst == 0.0,
          f"max |du| vs clean run = {worst:.1e}")

    # ---- fault injection: corrupted requests and lost replies ----
    from pid_baseline import FirmwarePID
    seeds = [1000, 1001]
    t, link = new_link(exe)
    link.apply_pid(FirmwarePID())
    clean = [run_episode(env_pid, HilController(link, MODE_PID, 1e-3), s) for s in seeds]
    t.close()
    t, link = new_link(exe, timeout=0.05, wrap=lambda x: FaultyTransport(x, corrupt_every=37, drop_reply_every=53))
    link.apply_pid(FirmwarePID())
    faulty = [run_episode(env_pid, HilController(link, MODE_PID, 1e-3), s) for s in seeds]
    ft, errs = t, link.step(0, 0, 0, 0).rx_errors
    identical = all(c == f for c, f in zip(clean, faulty))
    check("corrupted requests and lost replies are retried with bit-identical results", identical,
          f"{ft.corrupted} corrupted, {ft.dropped} replies dropped, {link.retries_used} retries, "
          f"target counted {errs} CRC errors")
    check("target reports CRC errors it saw", errs >= ft.corrupted > 0)
    t.close()

    # ---- watchdog ----
    t, link = new_link(exe, ["--watchdog-ms", "150"])
    link.reset(MODE_PID)
    r0 = link.step(0.05, 0.0, 0.0, 0.0)
    time.sleep(0.4)
    r1 = link.step(0.05, 0.0, 0.0, 0.0)
    check("silent host: target disarms itself, u = 0, WATCHDOG flag latched",
          r0.status == 0 and r1.u == 0.0 and (r1.status & ST_WATCHDOG) and (r1.status & ST_NOT_ARMED))
    link.reset(MODE_PID)
    r2 = link.step(0.05, 0.0, 0.0, 0.0)
    check("RESET re-arms after a watchdog trip", r2.status == 0 and r2.u != 0.0)
    t.close()

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
