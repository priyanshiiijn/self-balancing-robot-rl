"""Parameters for the wheeled-inverted-pendulum (WIP) simulation.

EVERY value under "nominal physical parameters" is a PLACEHOLDER GUESS for a small
(~0.5 kg) robot. Replace them with your Phase 5 system-identification results before
trusting any sim-vs-real comparison.
"""
from dataclasses import dataclass


@dataclass
class WipConfig:
    # ---- nominal physical parameters (REPLACE with measured values) ----
    wheel_radius: float = 0.0325       # m
    wheel_mass: float = 0.08           # kg, both wheels together
    wheel_width: float = 0.02          # m, for inertia only
    wheel_armature: float = 0.0015     # kg m^2, reflected motor-rotor inertia (gear^2 * rotor)
    chassis_mass: float = 0.40         # kg, everything above the axle
    chassis_size: tuple = (0.05, 0.10, 0.12)   # m (x, y, z), for inertia only
    l_com: float = 0.07                # m, axle -> chassis centre of mass
    tau_stall: float = 0.5             # N m, both motors at full duty and V_nominal
    omega_free: float = 25.0           # rad/s, no-load wheel speed at full duty
    deadzone: float = 0.05             # duty below which the wheels don't move
    battery_frac: float = 1.0          # V / V_nominal

    # ---- timing ----
    physics_dt: float = 0.001          # s (1 kHz, same as the firmware loop)
    policy_hz: int = 200               # policy rate (firmware runs the MLP every 5th tick)
    episode_s: float = 10.0
    tilt_limit: float = 0.5236         # rad (30 deg), same as firmware cutoff

    # ---- sensing model (nominal) ----
    delay_ms: int = 2                  # sensor-to-actuation delay in ms (read + DLPF + filter)
    pitch_noise: float = 0.001         # rad
    gyro_noise: float = 0.01           # rad/s
    speed_noise: float = 0.005         # m/s

    # ---- disturbances / commands ----
    push_rate: float = 1.5             # rad/s pitch-rate kick at push_scale = 1
    push_interval_s: float = 3.0       # mean time between pushes
    v_cmd_max: float = 0.3             # m/s

    # ---- domain randomization ranges ----
    r_chassis_mass: tuple = (0.80, 1.25)    # x nominal
    r_l_com: tuple = (0.80, 1.25)           # x nominal
    r_tau_stall: tuple = (0.75, 1.15)       # x nominal (motor variation + temperature)
    r_omega_free: tuple = (0.85, 1.10)      # x nominal
    r_armature: tuple = (0.70, 1.40)        # x nominal
    r_battery: tuple = (0.75, 1.00)         # absolute V/V_nom (sag)
    r_deadzone: tuple = (0.02, 0.09)        # absolute duty
    r_delay_ms: tuple = (1, 5)              # absolute, integer ms
    r_pitch_noise: tuple = (0.0005, 0.004)  # absolute rad
    r_gyro_noise: tuple = (0.005, 0.04)     # absolute rad/s
    r_speed_noise: tuple = (0.002, 0.02)    # absolute m/s
    r_gyro_bias: float = 0.03               # +- rad/s
    r_pitch_bias: float = 0.02              # +- rad (mounting offset / accel bias)


def build_xml(c: WipConfig) -> str:
    """MJCF for a planar wheeled pendulum. The wheel rolls without slip via an equality
    constraint (x = r * wheel_angle), so no contact simulation is needed.
    Positive pitch = leaning forward (+x). Positive wheel angle = rolling forward."""
    r, mw, w = c.wheel_radius, c.wheel_mass, c.wheel_width
    iw_y = 0.5 * mw * r * r
    iw_xz = mw * (3 * r * r + w * w) / 12.0
    sx, sy, sz = c.chassis_size
    m = c.chassis_mass
    ic_x = m / 12.0 * (sy * sy + sz * sz)
    ic_y = m / 12.0 * (sx * sx + sz * sz)     # pitch axis
    ic_z = m / 12.0 * (sx * sx + sy * sy)
    return f"""
<mujoco model="wheeled_inverted_pendulum">
  <compiler angle="radian" balanceinertia="true"/>
  <option timestep="{c.physics_dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.85 0.85 0.85 1"/>
    <body name="base" pos="0 0 {r}">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.001" diaginertia="1e-7 1e-7 1e-7"/>
      <body name="wheel">
        <joint name="wheel_j" type="hinge" axis="0 1 0" armature="{c.wheel_armature}"/>
        <inertial pos="0 0 0" mass="{mw}" diaginertia="{iw_xz} {iw_y} {iw_xz}"/>
        <geom type="cylinder" size="{r} {w}" euler="1.5708 0 0" rgba="0.2 0.2 0.2 1"/>
      </body>
      <body name="chassis">
        <joint name="pitch" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 {c.l_com}" mass="{m}" diaginertia="{ic_x} {ic_y} {ic_z}"/>
        <geom type="box" pos="0 0 {c.l_com}" size="{sx/2} {sy/2} {sz/2}" rgba="0.2 0.5 0.9 1"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="slide_x" joint2="wheel_j" polycoef="0 {r} 0 0 0" solref="0.004 1"/>
  </equality>
</mujoco>
"""
