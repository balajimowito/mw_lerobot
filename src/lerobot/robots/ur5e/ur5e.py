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

"""Universal Robots UR5e arm using the RTDE protocol.

Implements the LeRobot :class:`Robot` interface for the UR5e 6-DOF arm. Two
control modes are supported, selected by ``config.control_mode``:

* ``"joint"`` -- joint-position streaming with ``servoJ``. Action features are
  ``joint_0.pos ... joint_5.pos`` in **radians**.
* ``"ee"`` -- Cartesian end-effector control with ``servoL``. Action features
  are ``delta_x, delta_y, delta_z`` (metres after scaling). This matches the
  output of the ``gamepad`` teleoperator, so the default (identity) processors
  wire gamepad -> UR5e directly; the UR controller solves the inverse
  kinematics on-board (no URDF / placo required).

No gripper is controlled by this integration -- it is the 6-DOF arm only.

Note on units: RTDE reports and accepts joint angles in radians and TCP poses
as ``[x, y, z, rx, ry, rz]`` (metres / axis-angle radians). Those native units
are preserved throughout.
"""

import logging
import time
from functools import cached_property
from typing import Any

from lerobot.cameras import make_cameras_from_configs
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import require_package

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .config_ur5e import UR5eConfig

logger = logging.getLogger(__name__)

NUM_JOINTS = 6


class UR5e(Robot):
    """LeRobot-compatible UR5e arm driven over RTDE."""

    config_class = UR5eConfig
    name = "ur5e"

    def __init__(self, config: UR5eConfig):
        super().__init__(config)
        self.config = config

        if config.control_mode not in ("joint", "ee"):
            raise ValueError(
                f"control_mode must be 'joint' or 'ee', got {config.control_mode!r}"
            )

        self.robot_ip = config.ip

        # RTDE interfaces are created lazily in connect() so importing this
        # module (and the whole CLI) does not require ur_rtde to be installed.
        self.rtde_ctrl: Any | None = None
        self.rtde_rec: Any | None = None

        self.cameras = make_cameras_from_configs(config.cameras)

    # ── Feature spaces ─────────────────────────────────────────────────────
    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"joint_{i}.pos": float for i in range(NUM_JOINTS)}

    @property
    def _tcp_ft(self) -> dict[str, type]:
        # TCP pose in the base frame: position (m) + axis-angle orientation (rad)
        return {f"tcp.{k}": float for k in ("x", "y", "z", "rx", "ry", "rz")}

    @property
    def _ee_action_ft(self) -> dict[str, type]:
        return {"delta_x": float, "delta_y": float, "delta_z": float}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        # Observation is identical across control modes so datasets recorded in
        # one mode remain interpretable in the other.
        return {**self._motors_ft, **self._tcp_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        if self.config.control_mode == "ee":
            return dict(self._ee_action_ft)
        return dict(self._motors_ft)

    # ── Connection lifecycle ───────────────────────────────────────────────
    @property
    def is_connected(self) -> bool:
        return (
            self.rtde_ctrl is not None
            and self.rtde_rec is not None
            and self.rtde_ctrl.isConnected()
            and self.rtde_rec.isConnected()
            and all(cam.is_connected for cam in self.cameras.values())
        )

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        require_package("ur_rtde", extra="ur5e", import_name="rtde_control")

        import rtde_control
        import rtde_receive

        logger.info(f"Connecting to UR5e at {self.robot_ip} ...")
        self.rtde_ctrl = rtde_control.RTDEControlInterface(self.robot_ip)
        self.rtde_rec = rtde_receive.RTDEReceiveInterface(self.robot_ip)

        for cam in self.cameras.values():
            cam.connect()

        self.configure()
        logger.info(f"{self} connected (control_mode={self.config.control_mode}).")

    def configure(self) -> None:
        # No persistent motor configuration is required for the UR5e: control
        # parameters are passed per servo command. Hook for payload/TCP setup.
        pass

    # ── Calibration (no-op: UR has absolute encoders) ──────────────────────
    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    # ── Observation ────────────────────────────────────────────────────────
    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        start = time.perf_counter()

        joint_positions = self.rtde_rec.getActualQ()  # radians, length 6
        tcp_pose = self.rtde_rec.getActualTCPPose()    # [x,y,z,rx,ry,rz]

        obs_dict: dict[str, Any] = {
            f"joint_{i}.pos": float(joint_positions[i]) for i in range(NUM_JOINTS)
        }
        for key, val in zip(("x", "y", "z", "rx", "ry", "rz"), tcp_pose, strict=True):
            obs_dict[f"tcp.{key}"] = float(val)

        for cam_key, cam in self.cameras.items():
            cam_start = time.perf_counter()
            obs_dict[cam_key] = cam.read_latest()
            logger.debug(f"{self} read {cam_key}: {(time.perf_counter() - cam_start) * 1e3:.1f}ms")

        logger.debug(f"{self} get_observation took {(time.perf_counter() - start) * 1e3:.1f}ms")
        return obs_dict

    # ── Action ─────────────────────────────────────────────────────────────
    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        if self.config.control_mode == "ee":
            return self._send_ee_action(action)
        return self._send_joint_action(action)

    def _send_joint_action(self, action: RobotAction) -> RobotAction:
        if not all(key in self.action_features for key in action):
            raise ValueError(
                f"Invalid action {action}; expected keys {set(self.action_features)}"
            )

        goal_pos = {f"joint_{i}": float(action[f"joint_{i}.pos"]) for i in range(NUM_JOINTS)}

        # Clamp to per-joint hard limits.
        for name, pos in goal_pos.items():
            if name in self.config.joint_limits:
                lo, hi = self.config.joint_limits[name]
                clamped = max(lo, min(hi, pos))
                if clamped != pos:
                    logger.debug(f"Clamped {name} from {pos:.3f} to {clamped:.3f} rad")
                goal_pos[name] = clamped

        # Cap the per-step relative motion for safety (reads current joints).
        if self.config.max_relative_target is not None:
            present = self.rtde_rec.getActualQ()
            goal_present = {
                f"joint_{i}": (goal_pos[f"joint_{i}"], float(present[i]))
                for i in range(NUM_JOINTS)
            }
            goal_pos = ensure_safe_goal_position(goal_present, self.config.max_relative_target)

        target = [goal_pos[f"joint_{i}"] for i in range(NUM_JOINTS)]
        self.rtde_ctrl.servoJ(
            target,
            self.config.acceleration,
            self.config.speed,
            self.config.servoj_time,
            self.config.servoj_lookahead_time,
            self.config.servoj_gain,
        )
        return {f"joint_{i}.pos": target[i] for i in range(NUM_JOINTS)}

    def _send_ee_action(self, action: RobotAction) -> RobotAction:
        scale = self.config.ee_action_scale
        dx = float(action.get("delta_x", 0.0)) * scale
        dy = float(action.get("delta_y", 0.0)) * scale
        dz = float(action.get("delta_z", 0.0)) * scale

        # Apply the position delta to the live TCP pose; orientation is held.
        pose = list(self.rtde_rec.getActualTCPPose())
        pose[0] += dx
        pose[1] += dy
        pose[2] += dz

        # Clamp position to the optional workspace box.
        for axis, bounds in enumerate(
            (self.config.ee_bounds_x, self.config.ee_bounds_y, self.config.ee_bounds_z)
        ):
            if bounds is not None:
                lo, hi = bounds
                pose[axis] = max(lo, min(hi, pose[axis]))

        self.rtde_ctrl.servoL(
            pose,
            self.config.ee_acceleration,
            self.config.ee_speed,
            self.config.servoj_time,
            self.config.servoj_lookahead_time,
            self.config.servoj_gain,
        )
        return {"delta_x": dx, "delta_y": dy, "delta_z": dz}

    # ── Disconnect ─────────────────────────────────────────────────────────
    @check_if_not_connected
    def disconnect(self) -> None:
        if self.config.stop_on_disconnect:
            try:
                # Leave servo mode cleanly before dropping the connection.
                self.rtde_ctrl.servoStop()
                self.rtde_ctrl.stopScript()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"servoStop/stopScript failed during disconnect: {e}")

        if self.rtde_ctrl is not None:
            self.rtde_ctrl.disconnect()
        if self.rtde_rec is not None:
            self.rtde_rec.disconnect()
        self.rtde_ctrl = None
        self.rtde_rec = None

        for cam in self.cameras.values():
            cam.disconnect()

        logger.info(f"{self} disconnected.")
