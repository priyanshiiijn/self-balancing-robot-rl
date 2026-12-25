"""Small diagnostic for the HIL target: sends a fixed input sequence and compares the target's PID output with
the Python FirmwarePID, step by step. Prints status bits (1 not armed, 2 bad arg, 4 watchdog, 8 non-finite).

  python hil_diag.py --port COM5
  python hil_diag.py --exe ../balancer_hil_firmware/pc/hil_pc      # PC build (Linux/WSL only)
"""
import argparse
import collections
import math
import time

from hil_protocol import HilLink, ProcessTransport, SerialTransport, MODE_PID
from pid_baseline import FirmwarePID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--exe")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--cpu-hz", type=float, default=180e6)
    a = ap.parse_args()
    if bool(a.port) == bool(a.exe):
        ap.error("give exactly one of --port or --exe")

    t = ProcessTransport(a.exe) if a.exe else SerialTransport(a.port, a.baud)
    link = HilLink(t, timeout=0.5)
    k = (1e6 / a.cpu_hz) if t.unit == "cycles" else 1e-3

    pid = FirmwarePID()
    link.apply_pid(pid)
    link.reset(MODE_PID)
    pid.reset()

    status_count = collections.Counter()
    max_err, first_bad, rx_first = 0.0, None, None
    print(f"{'step':>5s} {'status':>6s} {'u target':>10s} {'u python':>10s} {'diff':>9s} {'us':>6s} {'rx_err':>6s}")
    for i in range(a.steps):
        pitch = 0.08 * math.sin(i / 40.0)            # +-4.6 deg
        rate = 0.8 * math.cos(i / 40.0) / 5.0
        speed = 0.2 * math.sin(i / 90.0)
        v_cmd = 0.1
        r = link.step(pitch, rate, speed, v_cmd)
        up = pid.act(pitch, rate, speed, v_cmd)
        status_count[r.status] += 1
        if r.status and first_bad is None:
            first_bad = i
        if rx_first is None and r.rx_errors:
            rx_first = i
        d = r.u - up
        if not r.status:
            max_err = max(max_err, abs(d))
        if i % 40 == 0 or (r.status and first_bad == i):
            print(f"{i:5d} {r.status:6d} {r.u:10.5f} {up:10.5f} {d:9.2e} {r.cycles * k:6.2f} {r.rx_errors:6d}")

    print("\nstatus counts (0 = ok):", dict(status_count))
    print("first step with non-zero status:", first_bad)
    print("first step with rx_errors > 0:", rx_first, "  final rx_errors:", r.rx_errors)
    print(f"max |u target - u python| over ok steps: {max_err:.2e}")

    # does the watchdog work, and does RESET recover?
    time.sleep(0.4)
    r = link.step(0.0, 0.0, 0.0, 0.0)
    print("after a 0.4 s pause, status =", r.status, "(board: expect 5 = not armed + watchdog)")
    link.reset(MODE_PID)
    r = link.step(0.0, 0.0, 0.0, 0.0)
    print("after RESET, status =", r.status, "(expect 0)")
    t.close()


if __name__ == "__main__":
    main()
