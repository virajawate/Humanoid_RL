import os
import sys
import time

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
        orientation = self.client.getQuaternionFromEuler(INIT_POSE[4:])

    def _load_robot(self, file_name:str, base_position:np.ndarray, base_orientation:np.ndarray) -> None:
        self.robot_id = self.client.loadURDF(
            file_name,
            base_position,
            base_orientation,
            useFixedBase=False,
            flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_USE_SELF_COLLISION,
        )

    def reset(self) -> None:
        self.client.resetBasePositionAndOrientation(self.robot_id, INIT_POSE[:3], self.client.getQuaternionFromEuler(INIT_POSE[4:]))
        # self.client.resetJointState(self.robot_id, j_id, j_pose, 0)

    def close(self) -> None:
        if self.client.isConnected():
            self.client.disconnected()
    
    def get_observation(self):
        pass

    def calculate_reward(self):
        pass

    def _get_robot_position(self) -> np.ndarray:
        robot_pose = self.client.getBasePositionAndOrientation(self.robot_id)
        return np.ndarray(robot_pose)
    
    def _set_joint_states(self):
        pass

    def _get_joint_states(self) -> np.ndarray:
        j_states = np.ndarray()
        j_num = self.client.getNumJoints(self.robot_id)
        for j in range(j_num):
            j_states.append(self.client.getJointInfo(self.robot_id, j))
        return j_states

    def _get_CoM(self):
        pass

    def _set_joint_neutral(self):
        pass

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

        self.action_vec = Box(
            low=self.robot.lower_j,
            high=self.robot.higher_j,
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
