"""Electric drive: gear, motor and inverter losses, and regenerative braking.

Loss model (physics-shaped, a few parameters that logs can identify):
    P_loss = P_constant + k_copper * torque^2 + k_iron * motor_speed
"""
from __future__ import annotations

import numpy as np


def motor_speed(speed, p):
    return np.asarray(speed, float) / p["wheel_radius_m"] * p["gear_ratio"]


def regen_availability(speed, p):
    """0 near standstill (friction brakes only), 1 above the fade-out speed."""
    low, high = p["regen_fade_low_mps"], p["regen_fade_high_mps"]
    return np.clip((np.asarray(speed, float) - low) / (high - low), 0.0, 1.0)


def losses(torque, omega, p):
    moving = np.clip(np.asarray(omega, float) / 5.0, 0.0, 1.0)
    return (p["loss_constant_w"] + p["loss_copper_w_per_nm2"] * np.square(torque)
            + p["loss_iron_w_per_rads"] * omega) * moving


def drive(wheel_power, speed, p):
    """Map power demanded at the wheels to motor torque, losses and DC electrical power."""
    wheel_power = np.asarray(wheel_power, float)
    traction = wheel_power / p["driveline_eff"]
    braking = wheel_power * p["driveline_eff"] * p["regen_fraction"] * regen_availability(speed, p)
    braking = np.maximum(braking, -p["regen_max_w"])
    shaft = np.where(wheel_power >= 0, traction, braking)
    omega = motor_speed(speed, p)
    torque = np.clip(shaft / np.maximum(omega, 10.0), -p["max_motor_torque_nm"], p["max_motor_torque_nm"])
    loss = losses(torque, omega, p)
    return {"shaft_power_w": shaft, "omega_rads": omega, "torque_nm": torque,
            "loss_w": loss, "electric_w": shaft + loss}
