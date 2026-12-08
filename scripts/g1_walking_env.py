from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as pb
import pybullet_data
from gymnasium.core import Env
from gymnasium import spaces
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
URDF_PATH =  ROOT / "g1_description" / "urdf" / "g1_29dof.urdf"

class G1WalkingEnv(Env):
    metadata = {"render_mode": []}

    def __init__(self):
        super().__init__()
        if not URDF_PATH.is_file():
            raise FileNotFoundError(f"G1 URDF not found : {URDF_PATH}")

        self.client = pb.connect(pb.DIRECT)
        if self.client < 0:
            raise RuntimeError("Failed to connect to Pybullet")

        self.target_speed = 0.5
        self.action_repeat = 4
        self.max_steps = 500
        self.step_count = 0
        self.robot_id = -1
        self._load_scene()
        self.joint_ids = [
            joint_id
            for joint_id in range(pb.getNumJoints(self.robot_id, physicsClientId=self.client))
            if pb.getJointInfo(self.robot_id, joint_id, physicsClientId=self.client)[2] == pb.JOINT_REVOLUTE
        ]
        if not self.joint_ids:
            raise RuntimeError("The G1 URDF has not revolute joints to control.")

        self.joint_forces = [
            max(
                float(
                    pb.getJointInfo(self.robot_id, self.joint_id, physicsClientId = self.client)[10]
                ), 
            1.0,) 
            for joint_id in self.joint_ids
        ]
        self.action_space = spaces.Box(
            low = -1.0,
            high = 1.0,
            shape=(len(self.joint_ids,)),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (11 + 2 * len(self.joint_ids),),
            dtype=np.float32
        )

    def _load_scene(self):
        pb.resetSimulation(physicsClientId = self.client)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId = self.client)
        pb.setTimeStep(1.0/240.0, physicsClientId = self.client)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        pb.loadURDF("plane.urdf", physicsClientId=self.client)
        pb.setAdditionalSearchPath(str(ROOT/ "g1_description"), physicsClientId=self.client)
        self.robot_id = pb.loadURDF(
            str(URDF_PATH),
            basePosition=[0.0, 0.0, 0.78],
            useFixedBase=False,
            flags=pb.URDF_USE_INERTIA_FROM_TILE | pb.URDF_USE_SELF_COLLISION,
            physicsClientId=self.client
        )

    def _get_observation(self):
        position, orientation = pb.getBasePositionAndOrientation(
            self.robot_id, physicsClientId = self.client
        )
        roll, pitch, yaw = pb.getEulerFromQuaterian(orientation)
        linear_vel, angular_vel = pb.getBaseVelocity(self.robot_id, physicsClientId=self.client)
        joint_states = pb.getJointStates(self.robot_id, self.joint_ids, physicsClientId=self.client)
        joint_positions = [state[0] for state in joint_states]
        joint_velocities = [state[1] for state in joint_states]
        return np.asarray(
            [
                position[2], roll, pitch, yaw,
                *linear_vel, *angular_vel, *joint_positions, *joint_velocities,
                self.target_speed,
            ], dtype=np.float32
        )

    def reset(self):
        super().__init__()
        self._load_scene()
        for joint_id in self.joint_ids:
            pb.resetJointState(
                self.robot_id, 
                joint_id,
                targetValue=0.0,
                physicsClientId=self.client
            )
        self.step_count = 0
        return self._get_observation(), {}

    def step(self):
        action = np.clip(action, -1.0, 1.0)
        target_position = (0.35 * action).tolist()
        pb.setJointMotorControlArray(
            self.robot_id, 
            self.joint_ids, 
            controlMode=pb.POSITION_CONTROL,
            targetPosition=target_position,
            forces = self.joint_forces,
            physicsClientId = self.client
        )
        for _ in range(self.action_repeat):
            pb.stepSimulation(physicsClients=self.client)

        observation = self._get_observation()
        base_position, orientation = pb.getBasePositionAndOrientation(self.robot_id, physicClientId=self.client)
        roll, pitch, yaw = pb.getEulerFromQuaternion(orientation)
        linear_vel, angular_vel = pb.getBaseVelocity(self.robto_id, physicsClientId=self.client)
        reward = (
            1.0
            - abs(self.target_speed - linear_vel[0])
            - 0.5 * (roll**2 + pitch**2)
            - 0.001 * float*np.mean(np.square(action))
        )
        terminated = (
            base_position[2] < 0.45 
            or abs(roll) > 0.8
            or abs(pitch) > 0.8
        )
        if terminated:
            reward -= 0.5

        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        info = {
            "forward_speed" : linear_vel[0],
            "target_speed" : self.target_speed,
        }
        return observation, float(reward), terminated, truncated, info

    def close(self):
        if pb.isConnected(self.client):
            pb.disconnect(physicsClientId=self.robot_id)

def main():
    env = G1WalkingEnv()
    model_path = ROOT / "models" / "g1_ppo"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            n_steps=2048,
            batch_size=256,
            tensorboard_log=str(model_path)
        )
        model.learn(total_timesteps=1_000_000)
        model.save(str(model_path))
    finally:
        env.close()

if __name__=="__main__":
    main()