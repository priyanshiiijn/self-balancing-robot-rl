"""Wire protocol, transports and link for the hardware-in-the-loop (HIL) target.
Mirrors balancer_hil_firmware/Core/Inc/hil_core.h: keep the two in sync."""
import os
import select
import struct
import subprocess
import time
from collections import namedtuple

SOF = b"\xA5\x5A"
REQ_LEN, RESP_LEN = 24, 18
T_STEP, T_RESET, T_SET = 1, 2, 3
MODE_PID, MODE_POLICY = 0, 1
ST_NOT_ARMED, ST_BAD_ARG, ST_WATCHDOG, ST_NONFINITE = 1, 2, 4, 8
PARAM_IDS = dict(ang_kp=0, ang_ki=1, ang_kd=2, vel_kp=3, vel_ki=4, vel_kd=5, deadzone=6)

Response = namedtuple("Response", "type status seq u cycles rx_errors")


def _make_table():
    tab = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        tab.append(c)
    return tab


_TAB = _make_table()


def crc16(data, crc=0xFFFF):
    """CRC16-CCITT-FALSE (check value for b'123456789' is 0x29B1)."""
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _TAB[((crc >> 8) ^ b) & 0xFF]
    return crc


def pack_request(type_, flags, seq, f0=0.0, f1=0.0, f2=0.0, f3=0.0):
    body = struct.pack("<BBH4f", type_, flags, seq & 0xFFFF, f0, f1, f2, f3)
    return SOF + body + struct.pack("<H", crc16(body))


class RespParser:
    """Stream parser with resync (same approach as the firmware parser)."""

    def __init__(self):
        self.buf = bytearray()
        self.bad_crc = 0

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            while self.buf and self.buf[0] != SOF[0]:
                del self.buf[0]
            if len(self.buf) >= 2 and self.buf[1] != SOF[1]:
                del self.buf[0]
                continue
            if len(self.buf) < RESP_LEN:
                return out
            frame = bytes(self.buf[:RESP_LEN])
            if crc16(frame[2:-2]) == struct.unpack("<H", frame[-2:])[0]:
                t, st, seq, u, cyc, err = struct.unpack("<BBHfIH", frame[2:-2])
                out.append(Response(t, st, seq, u, cyc, err))
                del self.buf[:RESP_LEN]
            else:
                self.bad_crc += 1
                del self.buf[0]


# ---------------------------------------------------------------- transports
class SerialTransport:
    """The Nucleo's ST-LINK virtual COM port (e.g. COM5 on Windows, /dev/ttyACM0 in WSL2)."""
    unit = "cycles"

    def __init__(self, port, baud=921600):
        import serial
        self.s = serial.Serial(port, baud, timeout=0, write_timeout=1.0)
        self.s.reset_input_buffer()

    def write(self, b):
        self.s.write(b)

    def read_some(self, timeout):
        self.s.timeout = max(timeout, 0.0)
        b = self.s.read(1)
        if b:
            b += self.s.read(self.s.in_waiting)
        return b

    def close(self):
        self.s.close()


class ProcessTransport:
    """The PC build of the same firmware core (pc/hil_pc), over pipes."""
    unit = "ns"

    def __init__(self, exe, args=()):
        self.p = subprocess.Popen([exe, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.fd = self.p.stdout.fileno()

    def write(self, b):
        self.p.stdin.write(b)

    def read_some(self, timeout):
        r, _, _ = select.select([self.fd], [], [], max(timeout, 0.0))
        return os.read(self.fd, 4096) if r else b""

    def close(self):
        try:
            self.p.stdin.close()
        finally:
            self.p.wait(timeout=2)


class FaultyTransport:
    """Wraps a transport to inject faults: corrupt one byte of every Nth request, and swallow the
    reply to every Mth request (the host must time out, retry, and still get identical results)."""

    def __init__(self, inner, corrupt_every=0, drop_reply_every=0):
        self.inner, self.ce, self.de = inner, corrupt_every, drop_reply_every
        self.unit, self.n, self.drop_next = inner.unit, 0, False
        self.corrupted = self.dropped = 0

    def write(self, b):
        self.n += 1
        if self.ce and self.n % self.ce == 0:
            b = bytearray(b)
            b[10] ^= 0x40
            b = bytes(b)
            self.corrupted += 1
        elif self.de and self.n % self.de == 0:
            self.drop_next = True
        self.inner.write(b)

    def read_some(self, timeout):
        data = self.inner.read_some(timeout)
        if data and self.drop_next:
            self.drop_next = False
            self.dropped += 1
            return b""
        return data

    def close(self):
        self.inner.close()


# ---------------------------------------------------------------- link
class HilLink:
    def __init__(self, transport, timeout=0.5, retries=5):
        self.t, self.timeout, self.retries = transport, timeout, retries
        self.seq = 0
        self.parser = RespParser()
        self.retries_used = 0
        self.rtt = []                     # seconds per successful exchange

    def _txrx(self, type_, flags=0, f=(0.0, 0.0, 0.0, 0.0)):
        self.seq = (self.seq + 1) & 0xFFFF
        req = pack_request(type_, flags, self.seq, *f)
        t_start = time.perf_counter()
        for _ in range(self.retries + 1):
            self.t.write(req)
            deadline = time.perf_counter() + self.timeout
            while True:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                for r in self.parser.feed(self.t.read_some(left)):
                    if r.seq == self.seq and r.type == (type_ | 0x80):
                        self.rtt.append(time.perf_counter() - t_start)
                        return r
                    # anything else is a stale reply to an earlier retry: ignore
            self.retries_used += 1
        raise TimeoutError(f"no reply to request type={type_} seq={self.seq} after {self.retries} retries")

    def reset(self, mode):
        r = self._txrx(T_RESET, mode)
        if r.status:
            raise RuntimeError(f"RESET rejected by target, status={r.status}")
        return r

    def set_param(self, name, value):
        r = self._txrx(T_SET, PARAM_IDS[name], (float(value), 0.0, 0.0, 0.0))
        if r.status:
            raise RuntimeError(f"SET {name} rejected by target, status={r.status}")

    def apply_pid(self, pid):
        """Push the gains of a pid_baseline.FirmwarePID to the target."""
        for name, val in dict(ang_kp=pid.ang.kp, ang_ki=pid.ang.ki, ang_kd=pid.ang.kd,
                              vel_kp=pid.vel.kp, vel_ki=pid.vel.ki, vel_kd=pid.vel.kd,
                              deadzone=pid.dz).items():
            self.set_param(name, val)

    def step(self, pitch, rate, speed, v_cmd):
        return self._txrx(T_STEP, 0, (pitch, rate, speed, v_cmd))
