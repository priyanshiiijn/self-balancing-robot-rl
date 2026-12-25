/*
 * Hardware-in-the-loop controller core. Portable C: no HAL, so the exact same file runs on the
 * Nucleo-F446RE and in the PC test harness (pc/hil_pc_main.c).
 *
 * Wire format (little-endian, both directions start with 0xA5 0x5A, CRC16-CCITT-FALSE
 * (poly 0x1021, init 0xFFFF) over every byte between the SOF and the CRC):
 *
 *   Request  (host -> target, 24 bytes)
 *     0  0xA5   1  0x5A   2  type   3  flags   4..5 seq(u16)
 *     6..9 f0   10..13 f1   14..17 f2   18..21 f3  (float32)   22..23 crc16
 *     STEP  (1): f0..f3 = pitch[rad], pitch_rate[rad/s], wheel_speed[m/s], v_cmd[m/s]
 *     RESET (2): flags = mode (0 = PID, 1 = POLICY). Clears all controller state, arms the target.
 *     SET   (3): flags = parameter id, f0 = value (see HIL_P_*)
 *
 *   Response (target -> host, 18 bytes)
 *     0  0xA5   1  0x5A   2  type|0x80   3  status   4..5 seq(u16)
 *     6..9 u (float32, motor drive in [-1,1])   10..13 cycles (u32, compute time)
 *     14..15 rx_errors (u16, CRC/unknown-type errors since boot)   16..17 crc16
 *
 * A request whose (seq, type, crc) equals the previously handled one is a host retry: the cached
 * response is re-sent and the controller is NOT stepped again.
 */
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifndef HIL_ENABLE_POLICY
#define HIL_ENABLE_POLICY 1          /* 0 = PID only (no policy_infer.c / policy_weights.h needed) */
#endif

#define HIL_REQ_LEN   24
#define HIL_RESP_LEN  18
#define HIL_SOF0      0xA5
#define HIL_SOF1      0x5A

enum { HIL_REQ_STEP = 1, HIL_REQ_RESET = 2, HIL_REQ_SET = 3 };
enum { HIL_MODE_PID = 0, HIL_MODE_POLICY = 1 };
enum { HIL_ST_NOT_ARMED = 1, HIL_ST_BAD_ARG = 2, HIL_ST_WATCHDOG = 4, HIL_ST_NONFINITE = 8 };
enum { HIL_P_ANG_KP = 0, HIL_P_ANG_KI, HIL_P_ANG_KD, HIL_P_VEL_KP, HIL_P_VEL_KI, HIL_P_VEL_KD,
       HIL_P_DEADZONE, HIL_P_COUNT };

void     Hil_Init(void);
void     Hil_Feed(uint8_t byte);        /* byte-wise parser: safe to call from an ISR            */
size_t   Hil_Poll(uint8_t *out);        /* main loop: handles one pending frame, returns reply
                                           length (HIL_RESP_LEN) or 0 if nothing to send          */
void     Hil_WatchdogExpire(void);      /* disarm: call when no frame arrived for too long        */
uint16_t Hil_Crc16(const uint8_t *d, size_t n);

/* ---- hooks the port must provide ---- */
uint32_t hil_port_cycles(void);         /* free-running counter (STM32: DWT->CYCCNT, PC: ns)      */
uint32_t hil_port_lock(void);           /* mask interrupts, return previous state                 */
void     hil_port_unlock(uint32_t state);
