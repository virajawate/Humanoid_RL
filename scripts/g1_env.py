import os
import sys
import time

import gymnasium as gym
import numpy as np
import pybullet as pb
import pybullet_data
import pybullet_utils.bullet_client as bc
from gymnasium import spaces

from pybullet_base import PybulletHumanoid

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_PACKAGE = os.path.join(PROJECT_ROOT, "g1_description")
G1_DESCRIPTION = os.path.join(G1_PACKAGE, "urdf")
G1_URDF = os.path.join(G1_DESCRIPTION, "g1_29dof.urdf")
INIT_POSE = [0.0, 0.0, 0.750]
INIT_ORIENTATION = [0.0, 0.0, 0.0]
SIMULATION_RATE = 960.0

CONTROL_RATE = 60.0
ACTION_SCALE = 0.35  # joint-angle offset (rad) from the default stance for an action of +-1
RESET_NOISE = 0.02  # max joint-angle noise (rad) added to the default stance on reset
MIN_BASE_HEIGHT = 0.45
MAX_TILT = 0.8  # roll/pitch (rad) beyond which the robot counts as fallen
ALIVE_BONUS = 1.0
TILT_COST = 0.5
EFFORT_COST = 0.05
FALL_PENALTY = 5.0

DEFAULT_JOINT_ANGLES = {
    "left_hip_pitch_joint": -0.1,
    "right_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3,
    "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "right_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": 0.3,
    "right_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.25,
    "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint": 0.97,
    "right_elbow_joint": 0.97,
    "left_wrist_roll_joint": 0.15,
    "right_wrist_roll_joint": -0.15,
}


class G1Humanoid(PybulletHumanoid):
    """Unitree G1 (29 DoF) in PyBullet, driven by joint position targets."""

    def __init__(self, client):
        if not os.path.isfile(G1_URDF):
            raise FileNotFoundError(f"g1_description URDF not found:\n{G1_URDF}")
        client.setAdditionalSearchPath(G1_PACKAGE)
        robot_id = client.loadURDF(
            G1_URDF,
            INIT_POSE,
            client.getQuaternionFromEuler(INIT_ORIENTATION),
            useFixedBase=False,
            flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_USE_SELF_COLLISION,
        )
        super().__init__(client, robot_id)

        joint_infos = [client.getJointInfo(robot_id, joint) for joint in self._movable_joints]
        self.joint_names = [info[1].decode("utf-8") for info in joint_infos]
        self.lower_limits = np.array([info[8] for info in joint_infos])
        self.upper_limits = np.array([info[9] for info in joint_infos])
        self.max_efforts = np.array([info[10] for info in joint_infos])
        self.default_positions = np.array(
            [DEFAULT_JOINT_ANGLES.get(name, 0.0) for name in self.joint_names]
        )
        self.num_actuators = len(self.joint_names)

        # The massless pelvis_contour_link shell overlaps the hip links, so keeping
        # it collidable makes the solver shove the robot around.
        contour_link = self._joint_names["pelvis_contour_joint"]
        for link in range(-1, client.getNumJoints(robot_id)):
            if link != contour_link:
                client.setCollisionFilterPair(
                    robot_id, robot_id, contour_link, link, enableCollision=0
                )
        self.reset(self.default_positions)

    def reset(self, joint_positions: np.ndarray) -> None:
        """Put the robot upright at INIT_POSE with the given joint angles and zero velocity."""
        self.client.resetBasePositionAndOrientation(
            self.robot_id, INIT_POSE, self.client.getQuaternionFromEuler(INIT_ORIENTATION)
        )
        self.client.resetBaseVelocity(self.robot_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        for joint, position in zip(self._movable_joints, joint_positions):
            self.client.resetJointState(self.robot_id, joint, float(position), 0.0)

    def set_joint_targets(self, positions: np.ndarray) -> None:
        """Command every movable joint to a target angle, limited by its effort rating."""
        self.client.setJointMotorControlArray(
            self.robot_id,
            self._movable_joints,
            pb.POSITION_CONTROL,
            targetPositions=positions.tolist(),
            forces=self.max_efforts.tolist(),
        )


class G1Env(gym.Env):
    """Keep the G1 upright while walking forward at `target_speed` (m/s).

    Action: one value in [-1, 1] per joint, scaled to a joint-angle offset from the
        default stance and applied as a position target.
    Observation: base height, roll/pitch/yaw, base linear and angular velocity,
        centre of mass relative to the base, joint angles and joint velocities.
    Reward: alive bonus minus speed error, tilt and joint effort; falling ends the
        episode with a penalty.
    """

    metadata = {"render_modes": ["human"], "render_fps": CONTROL_RATE}

    def __init__(
        self,
        render_mode: str | None = None,
        target_speed: float = 0.5,
        max_episode_steps: int = 500,
    ):
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.target_speed = target_speed
        self.max_episode_steps = max_episode_steps
        self.frame_skip = round(SIMULATION_RATE / CONTROL_RATE)
        self._step_count = 0

        if render_mode == "human":
            if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
                raise RuntimeError(
                    "render_mode='human' opens the PyBullet GUI, which needs a display "
                    "(DISPLAY is not set). Use render_mode=None to run headless."
                )
            self.client = bc.BulletClient(connection_mode=pb.GUI)
            self.client.resetDebugVisualizerCamera(
                cameraDistance=2.5,
                cameraYaw=50.0,
                cameraPitch=-20.0,
                cameraTargetPosition=[0.0, 0.0, 0.7],
            )
        else:
            self.client = bc.BulletClient(connection_mode=pb.DIRECT)
        self.client.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.client.setGravity(0.0, 0.0, -9.81)
        self.client.setTimeStep(1.0 / SIMULATION_RATE)
        self.client.loadURDF("plane.urdf")
        self.robot = G1Humanoid(self.client)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.robot.num_actuators,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13 + 2 * self.robot.num_actuators,),
            dtype=np.float32,
        )

    def _get_observation(self) -> np.ndarray:
        position, orientation = self.robot.get_position()
        roll, pitch, yaw = self.client.getEulerFromQuaternion(orientation)
        linear_velocity, angular_velocity = self.robot.get_velocity()
        return np.concatenate(
            [
                [position[2], roll, pitch, yaw],
                linear_velocity,
                angular_velocity,
                self.robot.get_center_of_mass() - position,
                self.robot.get_joint_position(),
                self.robot.get_joint_angular_velocity(),
            ]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        noise = self.np_random.uniform(-RESET_NOISE, RESET_NOISE, self.robot.num_actuators)
        self.robot.reset(self.robot.default_positions + noise)
        self._step_count = 0
        return self._get_observation(), {}

    def step(self, action: np.ndarray):
        started = time.perf_counter()
        action = np.clip(action, -1.0, 1.0)
        targets = np.clip(
            self.robot.default_positions + ACTION_SCALE * action,
            self.robot.lower_limits,
            self.robot.upper_limits,
        )
        self.robot.set_joint_targets(targets)
        for _ in range(self.frame_skip):
            self.client.stepSimulation()
        self._step_count += 1

        observation = self._get_observation()
        position, orientation = self.robot.get_position()
        roll, pitch, _ = self.client.getEulerFromQuaternion(orientation)
        linear_velocity, _ = self.robot.get_velocity()
        forward_speed = float(linear_velocity[0])
        effort = self.robot.get_joint_effort() / self.robot.max_efforts

        terminated = bool(
            position[2] < MIN_BASE_HEIGHT or abs(roll) > MAX_TILT or abs(pitch) > MAX_TILT
        )
        reward = (
            ALIVE_BONUS
            - abs(self.target_speed - forward_speed)
            - TILT_COST * (roll**2 + pitch**2)
            - EFFORT_COST * float(np.mean(np.square(effort)))
        )
        if terminated:
            reward -= FALL_PENALTY
        truncated = self._step_count >= self.max_episode_steps
        info = {"forward_speed": forward_speed, "base_height": float(position[2])}

        if self.render_mode == "human":
            # Pace the GUI to real time; the window redraws itself while stepping.
            time.sleep(max(0.0, 1.0 / CONTROL_RATE - (time.perf_counter() - started)))
        return observation, reward, terminated, truncated, info

    def render(self):
        """Nothing to draw: the PyBullet GUI window refreshes itself while stepping."""

    def close(self):
        if self.client is not None:
            if self.client.isConnected():
                self.client.disconnect()
            self.client = None

