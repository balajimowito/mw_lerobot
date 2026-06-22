# UR5e (Universal Robots) — LeRobot integration

6-DOF UR5e arm over the RTDE protocol. **No gripper** is controlled by this
integration (arm only). Joint angles are in **radians** (RTDE-native); the TCP
pose is `[x, y, z, rx, ry, rz]` (metres / axis-angle radians).

## Install

```bash
pip install -e ".[ur5e]"        # arm only
pip install -e ".[ur5e,gamepad]"  # arm + gamepad teleop
```

`ur-rtde` ships prebuilt wheels for Linux/macOS/Windows, so no system Boost/C++
toolchain is needed for a standard install.

## Prerequisites on the robot
- The UR control box and the host PC are on the same network; note the robot IP.
- On the pendant, **External Control / RTDE** must be enabled and the robot must
  be powered on and brake-released. servoJ/servoL require the arm to be running.

## Control modes

The robot exposes two `control_mode`s:

| mode    | action features                | streamed with | typical use                  |
|---------|--------------------------------|---------------|------------------------------|
| `joint` | `joint_0.pos … joint_5.pos`    | `servoJ`      | policy rollout / replay      |
| `ee`    | `delta_x, delta_y, delta_z`    | `servoL`      | gamepad / keyboard teleop    |

In `ee` mode the controller solves IK on-board, so **no URDF / placo is needed**.
The action keys match the `gamepad` teleoperator exactly, so the default
(identity) processors wire it through with no kinematics step.

## Gamepad teleoperation (end-effector)

```bash
lerobot-teleoperate \
  --robot.type=ur5e \
  --robot.ip=192.168.1.10 \
  --robot.control_mode=ee \
  --robot.ee_action_scale=0.02 \
  --robot.ee_bounds_x="[0.30, 0.55]" \
  --robot.ee_bounds_y="[-0.30, 0.30]" \
  --robot.ee_bounds_z="[0.05, 0.50]" \
  --teleop.type=gamepad \
  --teleop.use_gripper=false \
  --display_data=true
```

`ee_action_scale` is **metres of TCP travel per unit of gamepad deflection**
(the gamepad emits stick values in roughly `[-1, 1]`, not metres). Start small.
Set the `ee_bounds_*` workspace box to keep the TCP inside a safe region.

## Recording with cameras (joint mode example)

```bash
lerobot-record \
  --robot.type=ur5e \
  --robot.ip=192.168.1.10 \
  --robot.control_mode=joint \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }" \
  --robot.id=ur5e_lab \
  --teleop.type=gamepad --teleop.use_gripper=false \
  --dataset.repo_id=$HF_USER/ur5e_test --dataset.num_episodes=5
```

## Safety knobs
- `joint_limits`: per-joint hard clamp `[rad]` (defaults are conservative).
- `max_relative_target`: caps per-step joint motion (float or per-joint dict).
- `ee_bounds_x/y/z`: Cartesian workspace box in `ee` mode.
- `stop_on_disconnect`: calls `servoStop()` + `stopScript()` on disconnect.

## Notes
- Joint values are radians. If you later need degrees for dataset/policy
  compatibility, convert in a processor or extend the config.
- `is_calibrated` is always `True` (UR has absolute encoders); `calibrate()` is
  a no-op.
