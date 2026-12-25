# Hardware-in-the-loop (HIL) on the Nucleo-F446RE

The laptop simulates the robot (MuJoCo, `balancer_sim/`). The Nucleo is the robot's brain: it receives
the simulated sensor values over the ST-LINK USB serial port, runs the control law in C, and sends back
the motor drive. Nothing else needs to be bought.

```
 Laptop: WipEnv (MuJoCo) + hil_host.py   <-- USART2 / ST-LINK USB -->   Nucleo-F446RE: hil_core.c
   pitch, rate, wheel speed, v_cmd  ---------------------------------->   PID or exported RL policy
   motor drive u, compute cycles    <----------------------------------   (DWT cycle counter timing)
```

Be precise about what this proves: a controller, including a trained policy, runs correctly on a
Cortex-M4 in closed loop with a simulated plant, with measured compute time, memory use and fault
handling. It does **not** prove sim-to-real transfer. There is no physical robot.

## Layout

```
balancer_hil_firmware/
  Core/Inc/hil_core.h, hil_stm32.h      copy into your CubeIDE project's Core/Inc
  Core/Src/hil_core.c, hil_stm32.c      copy into Core/Src
  pc/hil_pc_main.c, Makefile            PC build of the same core (no board needed)
balancer_sim/                           new here: hil_protocol.py, hil_host.py, test_hil.py
                                        changed: c_export.py (adds policy_config.h), pid_baseline.py (gains)
```
`hil_core.c` has no HAL dependency. The Nucleo and the PC test build run the identical file.

## What is verified and what is not

Verified here on a PC (`python test_hil.py`, 18/18 checks pass): the protocol, the parser, both
controllers, retry handling, fault handling and watchdog, with the real host code driving the real core.
Replaying 30,000 recorded PID steps through the target matched Python to 3.5e-7. A random-weight network
matched to 3.6e-5 over 269 steps (float32 summation order differs from numpy). Closed loop with the target in the loop
gave the same outcomes and fall times as pure Python on the same seeds. With 566 corrupted requests and
385 dropped replies injected, results were bit-identical to a clean run.

NOT verified: anything that touches the STM32 HAL. `hil_stm32.c` passed a syntax check against stub
headers only. It has never run on a board, so expect to debug CubeMX settings, DMA and baud rate. The
policy tests use random weights because PyTorch could not be installed in my sandbox; no trained RL policy
has gone through this path yet. The on-target timing, flash and RAM numbers do not exist until you run it.

## Step by step

### A. Without the board (30 minutes)
1. Install gcc (WSL2: `sudo apt install build-essential`) and `pip install mujoco gymnasium pyserial numpy`.
2. Put `balancer_sim` and `balancer_hil_firmware` side by side. In `balancer_sim`: `python test_hil.py`.
   Expect `18/18 checks passed` (about a minute).
3. Try the host against the PC build: `cd balancer_hil_firmware/pc && make NOPOLICY=1`, then
   `python hil_host.py --exe ../balancer_hil_firmware/pc/hil_pc --mode pid --compare`.

### B. CubeMX project for the board
1. New project from the **Nucleo-F446RE** board preset (gives you `LD2_Pin` / `LD2_GPIO_Port`).
2. Clock: HSE bypass, HCLK 180 MHz. If you leave the default clock, pass `--cpu-hz` to the host.
3. USART2 (PA2/PA3, the ST-LINK virtual COM port): asynchronous, 8N1, **921600** baud (if you see
   errors, use 460800 and pass `--baud`). DMA: USART2_RX = **Circular**, byte width, increment memory;
   USART2_TX = Normal. NVIC: enable USART2 global and both DMA stream interrupts.
4. No FreeRTOS is needed. Generate code.
5. Copy the four firmware files into `Core/Inc` and `Core/Src`. In `main.c`:
   ```c
   #include "hil_stm32.h"
   /* after the MX_*_Init() calls: */  Hil_Stm32_Init();
   /* inside while (1): */            Hil_Stm32_Poll();
   ```
6. PID only first: add the symbol `HIL_ENABLE_POLICY=0` (Project > Properties > C/C++ Build > Settings >
   Preprocessor). Build and flash. LD2 blinks while the host is stepping it.

### C. Run PID on the board
`python hil_host.py --port COM5 --mode pid --episodes 20 --compare` (Windows COM port from Device
Manager; in WSL2 use usbipd and `/dev/ttyACM0`). The host pushes the gains from `pid_baseline.py` to the
target, then runs the episodes in lockstep. Expect the same survival as the Python reference; any
difference is a bug or a float32 edge case worth looking at.

### D. Run a trained policy on the board
1. Train: `python train_ppo.py` (3 seeds), then `python export_policy.py ppo_wip_s0.zip --out export/`.
2. Copy `policy_config.h`, `policy_weights.h`, `policy_infer.h`, `policy_infer.c` from `export/` into
   `Core/Inc` and `Core/Src`. Remove the `HIL_ENABLE_POLICY=0` symbol. Rebuild and flash.
3. `python hil_host.py --port COM5 --mode policy --policy-npz export/policy.npz --episodes 20 --compare`.

### E. What to record for your portfolio
- Target compute time per step (mean, p99, max, in microseconds) from the host summary.
- Flash and RAM: `arm-none-eabi-size` on the ELF, with and without the policy.
- Survival and RMS error for PID vs policy on identical seeds, 3 training seeds, mean and spread.
- The fault-injection results (`test_hil.py`) and the watchdog behavior.
- A "what went wrong" section.

## Protocol (details in `Core/Inc/hil_core.h`)
Little-endian. Request 24 bytes: `A5 5A | type | flags | seq u16 | 4 x float32 | crc16`. Reply 18 bytes:
`A5 5A | type|0x80 | status | seq u16 | u float32 | cycles u32 | rx_errors u16 | crc16`.
CRC16-CCITT-FALSE. Types: STEP (sensor values), RESET (flags = mode, clears state, arms), SET (flags =
parameter id, f0 = value). Status bits: 1 not armed, 2 bad argument, 4 watchdog tripped, 8 non-finite input.
A request identical to the previous one (same seq, type and CRC) gets the cached reply and does not step
the controller again, so host retries are safe. If no byte arrives for 250 ms while armed, the target
disarms and outputs u = 0 until the next RESET.

## Known limits
- The host is lockstep, not real time. The ST-LINK virtual COM port runs over USB with about 1 ms
  scheduling, so the round-trip number in the host summary is dominated by USB, not by your control loop.
  The honest on-target number is the DWT compute time. I did not build a real-time mode for that reason.
- On the PC build the `cycles` field is nanoseconds and says nothing about the Nucleo.
- Only the gains and dead zone can be changed at run time. The PID limits (0.2, 1.0, 0.15) and dt are
  compile-time constants in `hil_core.c` and must match `pid_baseline.py`.
- The policy path needs `POLICY_FRAME_DIM == 5` (the observation layout in `wip_env.py`).
- Every physical parameter in `wip_config.py` is still a placeholder until you measure a robot. The PID
  gains (`ang` 10 / 0 / 0.5, `vel` 0.6 / 0.1 / 0) were tuned for that placeholder robot only.
