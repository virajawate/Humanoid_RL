import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding

import pybullet as pb
import pybullet_data
import pybullet_utils.bullet_client as bc

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_PACKAGE = os.path.join(PROJECT_ROOT, "g1_description")
G1_DESCRIPTION = os.path.join(G1_PACKAGE, "urdf")
G1_URDF = os.path.join(G1_DESCRIPTION, "g1_29dof.urdf")
INIT_POSE = [0.0, 0.0, 0.750]
INIT_ORIENTATION = [0.0, 0.0, 0.0]
SIMULATION_RATE = 960.0

"""
Writing G1 Env without Ai
"""