"""Drive the G1 environment with random actions.

This is the skeleton of a training loop: at every step the agent picks an action,
G1Env applies it to the PyBullet robot and returns the next observation and reward.
The agent is random for now; replace `select_action` with a learned policy
(e.g. Stable-Baselines3 PPO) to start real training.
"""

import argparse

import pybullet as pb

from g1_env import G1Env


def select_action(env: G1Env, observation):
    """Random agent: ignores the observation and samples uniformly from the action space."""
    return env.action_space.sample()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the G1 Gymnasium env with random actions.")
    parser.add_argument("--total-steps", type=int, default=3000, help="environment steps to run")
    parser.add_argument("--headless", action="store_true", help="run without the PyBullet GUI")
    parser.add_argument("--seed", type=int, default=None, help="seed for the env and the random agent")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = G1Env(render_mode=None if args.headless else "human")
    env.action_space.seed(args.seed)

    returns = []
    try:
        observation, _ = env.reset(seed=args.seed)
        episode_return, episode_steps = 0.0, 0
        for _ in range(args.total_steps):
            action = select_action(env, observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            episode_steps += 1
            if terminated or truncated:
                returns.append(episode_return)
                outcome = "fell" if terminated else "time limit"
                print(
                    f"episode {len(returns):3d} | steps {episode_steps:3d} | "
                    f"return {episode_return:8.2f} | {outcome}"
                )
                observation, _ = env.reset()
                episode_return, episode_steps = 0.0, 0
    except KeyboardInterrupt:
        print("Stopped by user.")
    except pb.error:
        print("Lost the PyBullet connection (was the GUI window closed?).")
    finally:
        env.close()

    if returns:
        print(f"{len(returns)} episodes, mean return {sum(returns) / len(returns):.2f}")


if __name__ == "__main__":
    main()
