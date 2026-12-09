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
    metadata = {"render_mode": ["human", "direct"]}

    def __init__(self, render_mode="direct"):
        super().__init__()
        if not URDF_PATH.is_file():
            raise FileNotFoundError(f"G1 URDF not found : {URDF_PATH}")

        self.render_mode = render_mode
        
        # Check for X11 display availability for GUI mode
        if render_mode == "human":
            import os
            
            # If no DISPLAY is set, we're in a headless environment
            if not os.environ.get('DISPLAY'):
                print("GUI mode requested but running in headless environment.")
                print("No X server/display detected (DISPLAY not set).")
                print("Falling back to DIRECT (headless) mode.\n")
                print("To use GUI visualization:")
                print("• Run the script locally on your machine with a display")
                print("• Or use SSH X11 forwarding: ssh -X user@server\n")
                self.render_mode = "direct"
                print("Rendering the Win")
                connection_mode = pb.DIRECT
            else:
                connection_mode = pb.GUI
        else:
            connection_mode = pb.DIRECT
            
        self.client = pb.connect(connection_mode)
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
                    pb.getJointInfo(
                        self.robot_id, joint_id, physicsClientId=self.client
                    )[10]
                ),
                1.0,
            )
            for joint_id in self.joint_ids
        ]
        self.action_space = spaces.Box(
            low = -1.0,
            high = 1.0,
            shape=(len(self.joint_ids),),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (11 + 2 * len(self.joint_ids),),
            dtype=np.float32
        )

    def _load_scene(self):
        print("--"*70)
        print("Loading Scene")
        print("--"*70)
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
            flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_USE_SELF_COLLISION,
            physicsClientId=self.client,
        )

    def _get_observation(self):
        position, orientation = pb.getBasePositionAndOrientation(
            self.robot_id, physicsClientId = self.client
        )
        roll, pitch, yaw = pb.getEulerFromQuaternion(orientation)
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

    def reset(self, seed=None, options=None):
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

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        target_positions = (0.35 * action).tolist()
        print("--"*70)
        print("Moving the robot.")
        print("--"*70)

        pb.setJointMotorControlArray(
            self.robot_id,
            self.joint_ids,
            controlMode=pb.POSITION_CONTROL,
            targetPositions=target_positions,
            forces=self.joint_forces,
            physicsClientId=self.client,
        )
        for _ in range(self.action_repeat):
            pb.stepSimulation(physicsClientId=self.client)

        observation = self._get_observation()
        base_position, orientation = pb.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client
        )
        roll, pitch, yaw = pb.getEulerFromQuaternion(orientation)
        linear_vel, angular_vel = pb.getBaseVelocity(
            self.robot_id, physicsClientId=self.client
        )

        reward = (
            1.0
            - abs(self.target_speed - linear_vel[0])
            - 0.5 * (roll**2 + pitch**2)
            - 0.001 * float(np.mean(np.square(action)))
        )

        terminated = (
            base_position[2] < 0.45
            or abs(roll) > 0.8
            or abs(pitch) > 0.8
        )
        if terminated:
            reward -= 5.0

        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        info = {
            "forward_speed" : linear_vel[0],
            "target_speed" : self.target_speed,
        }
        return observation, float(reward), terminated, truncated, info

    def close(self):
        if pb.isConnected(self.client):
            pb.disconnect(physicsClientId=self.client)

    def render(self):
        if self.render_mode == "human":
            pass


def evaluate_policy(env, model, num_episodes=5):
    """Evaluate the trained model with GUI visualization."""
    env.render_mode = "human"
    for episode in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0
        done = False
        step = 0
        while not done and step < env.max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            step += 1
        print(f"Episode {episode + 1}: Total Reward: {total_reward:.2f}, Forward Speed: {info.get('forward_speed', 0):.3f}")


def main():
    import argparse
    import torch
    import os
    
    parser = argparse.ArgumentParser(description="G1 Walking Environment with RL Training")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--test", action="store_true", help="Test the model")
    parser.add_argument("--gui", action="store_true", help="Attempt GUI mode (requires X11/display)")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto", help="Device to use (default: auto)")
    
    args = parser.parse_args()
    
    # If no arguments specified, default to training
    if not args.train and not args.test:
        args.train = True
    
    # Warn about GUI mode in headless environment
    if args.gui and not os.environ.get('DISPLAY'):
        print("\n" + "="*70)
        print("⚠️  WARNING: GUI mode requested but running in HEADLESS environment")
        print("="*70)
        print("\nPyBullet GUI mode requires an X11 display server.")
        print("This environment does not have one available.\n")
        print("SOLUTIONS:")
        print("1. Run locally: Run this script on your local machine (Windows/Mac/Linux)")
        print("   Command: python3 scripts/g1_walking_env.py --train --gui\n")
        print("2. SSH X11 Forwarding:")
        print("   ssh -X user@server")
        print("   cd ~/Projects/Humanoid_RL")
        print("   source .hrl_env/bin/activate")
        print("   python3 scripts/g1_walking_env.py --train --gui\n")
        print("3. Continue without GUI:")
        print("   python3 scripts/g1_walking_env.py --train (no --gui flag)\n")
        print("Proceeding with HEADLESS training mode...")
        print("="*70 + "\n")
        args.gui = False  # Force disable GUI
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    model_path = ROOT / "models" / "g1_ppo"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if args.train:
        render_mode = "human" if args.gui else "direct"
        env = G1WalkingEnv(render_mode=render_mode)
        try:
            print(f"Training model (render_mode={env.render_mode}, device={device})...")
            model = PPO(
                "MlpPolicy",
                env,
                verbose=1,
                n_steps=2048,
                batch_size=256,
                tensorboard_log=str(ROOT / "runs" / "g1_ppo"),
                device=device,
            )
            model.learn(total_timesteps=1_000_000)
            model.save(str(model_path))
            print(f"\n✅ Model saved to {model_path}")
        finally:
            env.close()
    
    if args.test:
        render_mode = "human" if args.gui else "direct"
        env = G1WalkingEnv(render_mode=render_mode)
        try:
            if model_path.with_suffix(".zip").exists():
                model = PPO.load(str(model_path), env=env)
                print(f"Testing trained model (render_mode={render_mode})...")
                evaluate_policy(env, model, num_episodes=5)
            else:
                print(f"Model not found at {model_path}. Train first with --train flag.")
        finally:
            env.close()

if __name__ == "__main__":
    main()