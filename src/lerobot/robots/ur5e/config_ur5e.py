#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig

# Default conservative joint limits for the UR5e, in RADIANS.
# UR5e physical range is +/- 2*pi for every joint; we default to a tighter,
# safer envelope. Override per-deployment via the CLI / config.
DEFAULT_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "joint_0": (-3.14159, 3.14159),  # base
    "joint_1": (-3.14159, 0.0),      # shoulder (kept above the table by default)
    "joint_2": (-3.14159, 3.14159),  # elbow
    "joint_3": (-3.14159, 3.14159),  # wrist 1
    "joint_4": (-3.14159, 3.14159),  # wrist 2
    "joint_5": (-3.14159, 3.14159),  # wrist 3
}


@dataclass
class UR5eConfigBase:
    """Base configuration for the Universal Robots UR5e arm (RTDE).

    No gripper is configured: this integration controls the 6-DOF arm only.
    """

    # Network address of the UR control box (e.g. "192.168.1.10").
    ip: str

    # Control mode:
    #   "joint" -> action features are {joint_i.pos} (radians), streamed with servoJ.
    #   "ee"    -> action features are {delta_x, delta_y, delta_z} (Cartesian deltas),
    #              applied to the live TCP pose and streamed with servoL. This matches
    #              the gamepad teleoperator's output, so the default identity processors
    #              wire gamepad -> UR5e with no kinematics/URDF needed (the UR controller
    #              solves IK internally).
    control_mode: str = "joint"

    # ── servoJ streaming parameters (joint mode) ───────────────────────────
    # A finite period lets the controller gracefully hold the last target until
    # the next update, so a perfectly-timed 125 Hz stream is not required.
    acceleration: float = 0.5          # rad/s^2 (lead/limit for servoJ)
    speed: float = 0.5                 # rad/s
    servoj_time: float = 1.0 / 500.0   # control period [s]
    servoj_lookahead_time: float = 0.2 # smoothing [0.03, 0.2]
    servoj_gain: float = 100.0         # proportional gain [100, 2000]

    # ── servoL streaming parameters (ee mode) ──────────────────────────────
    ee_acceleration: float = 0.25      # m/s^2
    ee_speed: float = 0.25             # m/s

    # Meters of TCP travel per unit of gamepad delta. The gamepad emits stick
    # deflections in roughly [-1, 1] (NOT meters), so this scale converts a
    # fully-deflected stick into `ee_action_scale` metres of motion per control
    # step. Tune for your control-loop fps.
    ee_action_scale: float = 0.02

    # Optional Cartesian workspace box in the robot base frame [m]. TCP target
    # XYZ is clamped to this box every step when set. Format: (min, max) per axis.
    ee_bounds_x: tuple[float, float] | None = None
    ee_bounds_y: tuple[float, float] | None = None
    ee_bounds_z: tuple[float, float] | None = None

    # ── Safety (joint mode) ────────────────────────────────────────────────
    # Per-joint hard limits [rad]. Targets are clamped to these.
    joint_limits: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_JOINT_LIMITS)
    )

    # Caps the magnitude of the relative motion in a single step [rad]. A float
    # applies to all joints; a dict maps joint name -> cap. None disables.
    max_relative_target: float | dict[str, float] | None = None

    # Call servoStop() when disconnecting to leave the controller in a safe
    # (non-servo) state.
    stop_on_disconnect: bool = True

    # Camera configurations.
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


@RobotConfig.register_subclass("ur5e")
@dataclass
class UR5eConfig(RobotConfig, UR5eConfigBase):
    pass
