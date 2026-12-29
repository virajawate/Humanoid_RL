import os
import sys
import time
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
import pybullet as pb
import pybullet_data
import pybullet_utils.bullet_client as bc

from gymnasium.spaces import Box

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_PKG = os.path.join(PROJECT_ROOT, "g1_description")
G1_URDF = os.path.join(PROJECT_ROOT, "g1_description", "urdf", "g1_29dof.urdf")
INIT_POSE = np.array([0.0, 0.0, 0.75, 0.0, 0.0, 0.0])
SIM_RATE = 950.0

class G1Humanoid():
    """_summary_
    HUMANOID AGENT CLASS

    Raises:
        RuntimeError: _description_
    """
    def __init__(self, client:bc.BulletClient):
        self.client = client
        self.client.resetSimulation()
        self.client.setAdditionalSearchPath(G1_PKG)
        position = INIT_POSE[:3]
        orientation = np.ndarray(self.client.getQuaternionFromEuler(INIT_POSE[4:]))

        self._get_joint_limits()
        self._load_robot(G1_URDF, position, orientation)
        initial_pose = np.zeros(self.j_num, dtype=np.float32)
        self._set_joint_neutral(initial_pose)

    def _get_joint_limits(self) -> None:
        root = ET.parse(G1_URDF).getroot()
        limits = root.findall("./joint/limit")
        self.j_lower = np.array(
            [float(limit.attrib["lower"]) for limit in limits],
            dtype=np.float32,
        )
        self.j_upper = np.array(
            [float(limit.attrib["upper"]) for limit in limits],
            dtype=np.float32,
        )

    def _load_robot(self, file_name:str, base_position:np.ndarray, base_orientation:np.ndarray) -> None:
        try:
            self.robot_id = self.client.loadURDF(
                file_name,
                base_position,
                base_orientation,
                useFixedBase=False,
                flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_USE_SELF_COLLISION,
            )
            self.joint_indices = []
            j_R, j_P = self.client.JOINT_REVOLUTE, self.client.JOINT_PRISMATIC
            for j in range(self.client.getNumJoints(self.robot_id)):
                joint_info = self.client.getJointInfo(self.robot_id, j)
                joint_type = joint_info[2]
                if joint_type in [j_R, j_P]:
                    self.joint_indices.append(j)

            self.j_num = len(self.joint_indices)
        except Exception as ex:
            print(ex)

    def reset(self) -> None:
        self.client.resetBasePositionAndOrientation(self.robot_id, INIT_POSE[:3], self.client.getQuaternionFromEuler(INIT_POSE[4:]))

    def close(self) -> None:
        if self.client.isConnected():
            self.client.disconnected()
    
    def get_observation(self) -> np.ndarray:
        """_summary_
        Observation has JointStates, Robot's Velocity, COM

        Returns:
            np.ndarray: states for the robot.
        """
        joint_states, joint_velocity = self._get_joint_states()
        CoM = self._get_CoM()
        lin_vel, ang_vel = self._get_robot_velocity()

        observation = np.concat(joint_states, lin_vel, ang_vel, CoM)
        return observation

    def calculate_reward(self) -> np.float32:
        pass

    def _get_robot_position(self) -> np.ndarray:
        """_summary_
        The Function gives Robot 6D pose
        Returns:
            np.ndarray: Robot Base Position 
        """
        robot_pose = self.client.getBasePositionAndOrientation(self.robot_id)
        return np.ndarray(robot_pose)
    
    def _set_joint_states(self, joint_pose: np.ndarray | None = None) -> None:
        target_positions = np.asarray(target_positions, dtype=np.float32)

        if target_positions.shape != (self.j_num,):
            raise ValueError(
                f"joint_pose must contain {self.j_num} positions, "
                f"got shape {target_positions.shape}"
            )
        if not np.all(np.isfinite(target_positions)):
            raise ValueError("joint_pose must contain only finite values")
        if np.any(target_positions < self.j_lower) or np.any(
            target_positions > self.j_upper
        ):
            raise ValueError("joint_pose is outside the robot's joint limits")

        self.client.setJointMotorControlArray(
            self.robot_id,
            self.joint_indices,
            pb.POSITION_CONTROL,
            targetPositions=target_positions.tolist(),
        )

    def _get_joint_states(self) -> tuple:
        """_summary_
        Function for getting joint position and velocity

        Returns: Tuple
            np.ndarray: j_position
            np.ndarray: j_velocity
        """
        j_states = self.client.getJointStates(self.robot_id, self.joint_indices)
        j_position = np.array([state[0] for state in j_states])
        j_velocity = np.array([state[1] for state in j_states])
        # j_torques = np.array([state[2] for state in j_states])
        # j_efforts = np.array([state[3] for state in j_states])
        return (j_position, j_velocity)

    def _get_CoM(self) -> np.ndarray:
        """_summary_
        The function for calculating center of gravity
        
        Raises:
            ValueError: When Mass is negative.

        Returns:
            ndarray: Center of Gravity
        """
        total_mass = 0.0
        weighted_position = np.zeros(3)
        base_pos, _ = self.client.getBasePositionAndOrientation(self.robot_id)
        dynamics = self.client.getDynamicsInfo(self.robot_id, -1)
        base_mass = dynamics[0]
        total_mass += base_mass
        weighted_position += base_mass * np.array(base_pos)
        for link_idx in range(self.client.getNumJoints(self.robot_id)):
            link_state = self.client.get_linkState(
                self.robot_id,
                link_idx,
                computeLinkVelocity=0
            )
            com_position = np.array(link_state[0])
            link_mass = self.client.getDynamicsInfo(self.robot_id, link_idx)[0]
            total_mass += link_mass
            weighted_position += link_mass * com_position

        if total_mass <= 0:
            raise ValueError("Robot total mass must be positive")
        return weighted_position/total_mass

    def _get_robot_velocity(self):
        """_summary_
        This function for robot base link velocity.
        Returns:
            ndarray: Array of velocity [Linear, Angular]
        """
        lin_vel, ang_vel = self.client.getBaseVelocity(self.robot_id)
        return np.concat(np.asarray(lin_vel, dtype=np.float32), np.asarray(ang_vel, dtype=np.float32))

    def _set_joint_neutral(self, joint_pose: np.ndarray | None = None) -> None:
        """
        Command every movable joint to a target pose.

        Passing ``None`` commands the neutral pose (all joint angles zero).
        """
        target_positions = (
            np.zeros(self.j_num, dtype=np.float32)
            if joint_pose is None
            else np.asarray(joint_pose, dtype=np.float32)
        )
        self._set_joint_states(target_positions)

    def dim_check(self) -> bool:
        assert self.j_upper.size() == self.j_lower.size() == self.j_num

class G1HumanoidEnv(gym.Env):
    """
    HUMANOID ENV AGENT
    """
    def __init__(self, position:np.array, render_mode:str="rgb_array"):
        if render_mode=="human":
            if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
                self.connection_mode = pb.DIRECT
                raise RuntimeError(
                    "render_mode='human' opens the PyBullet GUI, which needs a display "
                    "(DISPLAY is not set). Using render_mode=None to run headless."
                )
            self.connection_mode = pb.GUI
        else:
            self.connection_mode = pb.DIRECT
        
        self.client = bc.BulletClient(connection_mode=self.connection_mode)
        self.client.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.client.setGravity(0.0, 0.0, -10.0)
        self.client.setTimeStep(1.0 / SIM_RATE)
        self.client.loadURDF("plane.urdf")
        self.robot = G1Humanoid(self.client)
        assert self.robot.dim_check()

        self.action_vec = Box(
            low=self.robot.j_lower,
            high=self.robot.j_upper,
            shape=(self.robot.num_joints,),
            dtype=np.float32
        )
        self.observation_vec = Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.robot.obs_size,),
            dtype=np.float32
        )

    def _get_obs(self):
        pass

    def reset(self):
        pass

    def reward(self):
        pass

    def step(self):
        pass

    def close(self):
        pass
