from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as pb
import pybullet_data
from gymnasium.core import Env
from gymnasium.spaces.space import Space
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
URDF_PATH =  ROOT / "g1_description" / "urdf" / "g1_29dof.urdf"

class G1WalkingEnv(Env):
    metadata = {"render_mode": []}

    def __init__(self):
        super().__init__()
        pass

    def _load_scene(self):
        pass

    def _get_observation(self):
        pass

    def reset(self):
        pass

    def step(self):
        pass

    def close(self):
        pass