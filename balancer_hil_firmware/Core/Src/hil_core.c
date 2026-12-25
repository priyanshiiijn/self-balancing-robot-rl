#include "hil_core.h"
#include <math.h>
#include <string.h>

#if HIL_ENABLE_POLICY
#include "policy_config.h"
#include "policy_infer.h"
#define N_FR POLICY_N_FRAMES
#define FR_D POLICY_FRAME_DIM
#if POLICY_FRAME_DIM != 5
#error "hil_core.c builds 5-value frames: [pitch, rate, speed, prev_action, v_cmd]"
#endif
#else
#define N_FR 1
#define FR_D 5
#endif

/* ---- default PID gains: keep identical to balancer_sim/pid_baseline.py FirmwarePID ----
 * (gains are overridable at run time with SET frames; limits below are compile-time)   */
#define DEF_ANG_KP 10.0f
#define DEF_ANG_KI 0.0f
#define DEF_ANG_KD 0.5f
#define DEF_VEL_KP 0.6f
#define DEF_VEL_KI 0.1f
#define DEF_VEL_KD 0.0f
#define DEF_DEADZONE 0.05f
#define ANG_I_LIM 0.2f
#define ANG_OUT_LIM 1.0f
#define TILT_TARGET_MAX 0.15f
#define DT_INNER 0.001f
#define DT_OUTER 0.01f
#define OUTER_DIV 10

typedef struct { float kp, ki, kd, i, i_lim, out_lim; } hil_pid_t;

static struct {
    /* byte parser (ISR side) */
    uint8_t pbuf[HIL_REQ_LEN];
    uint8_t pn;
    uint8_t frame[HIL_REQ_LEN];
    volatile uint8_t ready;
    volatile uint16_t rx_errors;
    volatile uint16_t overruns;
    /* session */
    uint8_t armed, tripped, mode, first;
    hil_pid_t ang, vel;
    float deadzone, tilt_target, last_u;
    uint32_t pid_n;
    float frames[N_FR][FR_D];                /* [0] = newest */
    /* retry cache */
    uint8_t have_last, last_type;
    uint16_t last_seq, last_crc;
    uint8_t last_resp[HIL_RESP_LEN];
} S;

/* ------------------------------------------------------------------ helpers */
static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static float rd_f32(const uint8_t *p) { float f; memcpy(&f, p, 4); return f; }
static void wr_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void wr_u32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void wr_f32(uint8_t *p, float f) { memcpy(p, &f, 4); }
static float clampf(float x, float lim) { return x > lim ? lim : (x < -lim ? -lim : x); }

uint16_t Hil_Crc16(const uint8_t *d, size_t n)
{
    uint16_t c = 0xFFFF;
    while (n--) {
        c ^= (uint16_t)(*d++) << 8;
        for (int i = 0; i < 8; i++) c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
    }
    return c;
}

/* ------------------------------------------------------------------ parser */
static void shift1(void)
{
    S.pn--;
    memmove(S.pbuf, S.pbuf + 1, S.pn);
}

void Hil_Feed(uint8_t b)
{
    S.pbuf[S.pn++] = b;
    for (;;) {
        while (S.pn >= 1 && S.pbuf[0] != HIL_SOF0) shift1();          /* hunt for SOF0     */
        if (S.pn >= 2 && S.pbuf[1] != HIL_SOF1) { shift1(); continue; }
        if (S.pn < HIL_REQ_LEN) return;                                /* need more bytes   */
        if (Hil_Crc16(S.pbuf + 2, HIL_REQ_LEN - 4) == rd_u16(S.pbuf + HIL_REQ_LEN - 2)) {
            if (S.ready) S.overruns++;                                 /* host sent too fast */
            memcpy(S.frame, S.pbuf, HIL_REQ_LEN);
            S.ready = 1;
            S.pn = 0;
            return;
        }
        S.rx_errors++;                                                 /* bad CRC: resync    */
        shift1();
    }
}

/* ------------------------------------------------------------------ controllers */
static float pid_step(hil_pid_t *p, float err, float derr, float dt)
{
    p->i = clampf(p->i + p->ki * err * dt, p->i_lim);                  /* clamp = anti-windup */
    return clampf(p->kp * err + p->i + p->kd * derr, p->out_lim);
}

static float run_pid(float pitch, float rate, float v, float v_cmd)
{
    if (S.pid_n % OUTER_DIV == 0) S.tilt_target = pid_step(&S.vel, v_cmd - v, 0.0f, DT_OUTER);
    S.pid_n++;
    float u = pid_step(&S.ang, pitch - S.tilt_target, rate, DT_INNER);
    if (fabsf(u) > 0.001f) u += copysignf(S.deadzone, u);              /* dead-zone compensation */
    return clampf(u, 1.0f);
}

#if HIL_ENABLE_POLICY
static float run_policy(float pitch, float rate, float v, float v_cmd)
{
    static const float scale[FR_D] = POLICY_OBS_SCALE_INIT;
    const float f[FR_D] = { pitch / scale[0], rate / scale[1], v / scale[2],
                            S.last_u / scale[3], v_cmd / scale[4] };
    if (S.first) {                                                     /* env.reset() fills the stack */
        for (int k = 0; k < N_FR; k++) memcpy(S.frames[k], f, sizeof f);
        S.first = 0;
    } else {
        for (int k = N_FR - 1; k > 0; k--) memcpy(S.frames[k], S.frames[k - 1], sizeof f);
        memcpy(S.frames[0], f, sizeof f);
    }
    float obs[N_FR * FR_D];
    for (int k = 0; k < N_FR; k++) memcpy(obs + k * FR_D, S.frames[k], sizeof f);
    return Policy_Infer(obs);
}
#endif

/* ------------------------------------------------------------------ session */
static void set_defaults(void)
{
    S.ang = (hil_pid_t){ DEF_ANG_KP, DEF_ANG_KI, DEF_ANG_KD, 0.0f, ANG_I_LIM, ANG_OUT_LIM };
    S.vel = (hil_pid_t){ DEF_VEL_KP, DEF_VEL_KI, DEF_VEL_KD, 0.0f, TILT_TARGET_MAX, TILT_TARGET_MAX };
    S.deadzone = DEF_DEADZONE;
}

void Hil_Init(void)
{
    memset(&S, 0, sizeof S);
    set_defaults();
}

void Hil_WatchdogExpire(void)
{
    if (S.armed) {
        S.armed = 0;
        S.tripped = 1;                                                 /* latched until RESET */
    }
}

static uint8_t do_reset(uint8_t mode)
{
    S.armed = 0;
    if (mode > HIL_MODE_POLICY || (mode == HIL_MODE_POLICY && !HIL_ENABLE_POLICY)) return HIL_ST_BAD_ARG;
    S.mode = mode;
    S.ang.i = S.vel.i = 0.0f;
    S.pid_n = 0;
    S.tilt_target = S.last_u = 0.0f;
    S.first = 1;
    S.tripped = 0;
    S.armed = 1;
    return 0;
}

static uint8_t do_set(uint8_t id, float val)
{
    if (id >= HIL_P_COUNT || !isfinite(val)) return HIL_ST_BAD_ARG;
    switch (id) {
    case HIL_P_ANG_KP: S.ang.kp = val; break;
    case HIL_P_ANG_KI: S.ang.ki = val; break;
    case HIL_P_ANG_KD: S.ang.kd = val; break;
    case HIL_P_VEL_KP: S.vel.kp = val; break;
    case HIL_P_VEL_KI: S.vel.ki = val; break;
    case HIL_P_VEL_KD: S.vel.kd = val; break;
    default:           S.deadzone = val; break;
    }
    return 0;
}

static uint8_t do_step(float pitch, float rate, float v, float v_cmd, float *u)
{
    *u = 0.0f;
    if (!S.armed) return (uint8_t)(HIL_ST_NOT_ARMED | (S.tripped ? HIL_ST_WATCHDOG : 0));
    if (!isfinite(pitch) || !isfinite(rate) || !isfinite(v) || !isfinite(v_cmd))
        return HIL_ST_NONFINITE;                                       /* state left untouched */
#if HIL_ENABLE_POLICY
    *u = (S.mode == HIL_MODE_POLICY) ? run_policy(pitch, rate, v, v_cmd) : run_pid(pitch, rate, v, v_cmd);
#else
    *u = run_pid(pitch, rate, v, v_cmd);
#endif
    S.last_u = *u;
    return 0;
}

size_t Hil_Poll(uint8_t *out)
{
    uint8_t f[HIL_REQ_LEN];
    uint32_t st = hil_port_lock();
    if (!S.ready) { hil_port_unlock(st); return 0; }
    memcpy(f, S.frame, HIL_REQ_LEN);
    S.ready = 0;
    hil_port_unlock(st);

    const uint8_t type = f[2], flags = f[3];
    const uint16_t seq = rd_u16(f + 4), crc = rd_u16(f + HIL_REQ_LEN - 2);

    if (S.have_last && seq == S.last_seq && type == S.last_type && crc == S.last_crc) {
        memcpy(out, S.last_resp, HIL_RESP_LEN);                        /* host retry: replay */
        return HIL_RESP_LEN;
    }

    uint8_t status = 0;
    float u = 0.0f;
    uint32_t cycles = 0;
    switch (type) {
    case HIL_REQ_RESET: status = do_reset(flags); break;
    case HIL_REQ_SET:   status = do_set(flags, rd_f32(f + 6)); break;
    case HIL_REQ_STEP: {
        const uint32_t t0 = hil_port_cycles();
        status = do_step(rd_f32(f + 6), rd_f32(f + 10), rd_f32(f + 14), rd_f32(f + 18), &u);
        cycles = hil_port_cycles() - t0;
        break;
    }
    default:
        S.rx_errors++;                                                 /* unknown type: ignore */
        return 0;
    }

    out[0] = HIL_SOF0; out[1] = HIL_SOF1;
    out[2] = (uint8_t)(type | 0x80);
    out[3] = status;
    wr_u16(out + 4, seq);
    wr_f32(out + 6, u);
    wr_u32(out + 10, cycles);
    wr_u16(out + 14, S.rx_errors);
    wr_u16(out + 16, Hil_Crc16(out + 2, HIL_RESP_LEN - 4));

    memcpy(S.last_resp, out, HIL_RESP_LEN);
    S.have_last = 1; S.last_type = type; S.last_seq = seq; S.last_crc = crc;
    return HIL_RESP_LEN;
}
