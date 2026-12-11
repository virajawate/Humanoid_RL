from abc import ABC
from typing import Sequence

import numpy as np
import pybullet as pb

JointSelector = int | str | Sequence[int | str] | None


class PybulletHumanoid(ABC):
    """Convenience wrapper over a PyBullet humanoid.

    `client` is a pybullet module or a `BulletClient`; `robot_id` is the body id
    returned by `loadURDF`. Subclasses add environment-specific behaviour.
    """

    def __init__(self, client, robot_id: int):
        self.client = client
        self.robot_id = robot_id
        self._joint_names: dict[str, int] = {}
        self._movable_joints: list[int] = []
        for i in range(self.client.getNumJoints(robot_id)):
            info = self.client.getJointInfo(robot_id, i)
            self._joint_names[info[1].decode("utf-8")] = i
            if info[2] != pb.JOINT_FIXED:
                self._movable_joints.append(i)

    def _resolve_joints(self, joint: JointSelector) -> list[int]:
        if joint is None:
            return list(self._movable_joints)
        if isinstance(joint, (int, str)):
            joint = [joint]
        return [self._joint_names[j] if isinstance(j, str) else int(j) for j in joint]

    def get_center_of_mass(self) -> np.ndarray:
        """Whole-body center of mass in world frame, shape (3,)."""
        base_mass = self.client.getDynamicsInfo(self.robot_id, -1)[0]
        base_pos, _ = self.client.getBasePositionAndOrientation(self.robot_id)
        total = base_mass
        weighted = base_mass * np.asarray(base_pos)
        for i in range(self.client.getNumJoints(self.robot_id)):
            mass = self.client.getDynamicsInfo(self.robot_id, i)[0]
            # Link state index 0 is the link's center of mass in world frame.
            com = self.client.getLinkState(self.robot_id, i)[0]
            weighted = weighted + mass * np.asarray(com)
            total += mass
        return weighted / total

    def get_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Base (linear, angular) velocity in world frame, each shape (3,)."""
        lin, ang = self.client.getBaseVelocity(self.robot_id)
        return np.asarray(lin), np.asarray(ang)

    def get_position(self) -> tuple[np.ndarray, np.ndarray]:
        """Base (position, orientation quaternion xyzw) in world frame."""
        pos, orn = self.client.getBasePositionAndOrientation(self.robot_id)
        return np.asarray(pos), np.asarray(orn)

    def get_joint_position(self, joint: JointSelector = None) -> np.ndarray:
        """Joint angle(s). `joint` is an index/name, a sequence, or None for all movable joints."""
        indices = self._resolve_joints(joint)
        states = self.client.getJointStates(self.robot_id, indices)
        return np.array([s[0] for s in states])

    def get_joint_effort(self, joint: JointSelector = None) -> np.ndarray:
        """Applied joint torque(s). `joint` is an index/name, a sequence, or None for all movable joints."""
        indices = self._resolve_joints(joint)
        states = self.client.getJointStates(self.robot_id, indices)
        return np.array([s[3] for s in states])

    def get_joint_angular_velocity(self, joint: JointSelector = None) -> np.ndarray:
        """Joint angular velocit(ies). `joint` is an index/name, a sequence, or None for all movable joints."""
        indices = self._resolve_joints(joint)
        states = self.client.getJointStates(self.robot_id, indices)
        return np.array([s[1] for s in states])
