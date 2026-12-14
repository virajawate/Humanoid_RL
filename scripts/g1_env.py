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
G1_URDF = os.path.join(PROJECT_ROOT, "g1_description", "urdf", "g1_29dof.urdf")
INIT_POSE = np.array([0.0, 0.0, 0.75, 0.0, 0.0, 0.0])
SIM_RATE = 950.0

class G1Humanoid():
    """_summary_
    HUMANOID AGENT CLASS

    Raises:
        RuntimeError: _description_
    """
    def __init__(self):
        pass

    def reset(self):
        pass

    def get_observation(self):
        pass
    
    def get_joint_states(self):
        pass

    def get_robot_position(self):
        pass
    
    def set_joint_states(self):
        pass

    def get_joint_states(self):
        pass

    def get_CoM(self):
        pass

    def set_joint_neutral(self):
        pass

class G1HumanoidEnv():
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
        
        self.bc = bc.BulletClient(connection_mode=self.connection_mode)
        self.bc.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.bc.setGravity(0.0, 0.0, -10.0)
        self.bc.setTimeStep(1.0 / SIM_RATE)
        self.bc.loadURDF("plane.urdf")
        self.robot = G1Humanoid(self.bc)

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

    def get_obs(self):
        pass

    def reset(self):
        pass

    def reward(self):
        pass

    def step(self):
        pass

    def close(self):
        pass
