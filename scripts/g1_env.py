import os
import sys
import time

import gymnasium as gym
import numpy as np
import pybullet as pb
import pybullet_data
import pybullet_utils.bullet_client as bc

from gymnasium.spaces import Space

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_URDF = os.path.join(PROJECT_ROOT, "g1_description", "urdf", "g1_29dof.urdf")
INIT_POSE = [0.0, 0.0, 0.75, 0.0, 0.0, 0.0]
SIM_RATE = 950.0

class G1Humanoid():
    """
    HUMANOID ENV AGENT
    """
    def __init__(self):
        pass

    def get_obs(self):
        pass

    def reset(self):
        pass

    def set_joint_states(self):
        pass

    def get_joint_states(self):
        pass

    def get_CoM(self):
        pass

    def set_joint_neutral(self):
        pass