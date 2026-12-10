from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class PybulletHumanoid(ABC):
    """Abstract convenience interface over a PyBullet humanoid."""

    def __init__(self):
        super().__init__()
        

    @abstractmethod
    def get_center_of_mass(self) -> np.ndarray:
        """Whole-body center of mass position, shape (3,)."""

    @abstractmethod
    def get_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Whole-humanoid (linear, angular) velocity of the base, each shape (3,)."""

    @abstractmethod
    def get_position(self) -> tuple[np.ndarray, np.ndarray]:
        """Whole-humanoid (position, orientation quaternion xyzw) of the base."""

    @abstractmethod
    def get_joint_effort(self, joint: int | str | Sequence[int | str] | None = None) -> np.ndarray:
        """Applied joint torque(s). `joint` is an index/name, a sequence of them, or None for all."""

    @abstractmethod
    def get_joint_angular_velocity(
        self, joint: int | str | Sequence[int | str] | None = None
    ) -> np.ndarray:
        """Joint angular velocit(ies). `joint` is an index/name, a sequence of them, or None for all."""
