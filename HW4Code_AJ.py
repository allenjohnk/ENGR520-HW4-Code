#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 23 21:26:41 2026

@author: allenjohn
"""


import sys
import traceback

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np



# Section A - Q-learning

def train_q_learning(
    episodes=5000,
    alpha=0.8,
    gamma=0.95,
    epsilon_start=1.0,
    epsilon_decay=0.995,
    epsilon_min=0.05,
):
    """Train a tabular Q-learning agent on FrozenLake-v1."""

    print("\n=== Training Q-learning agent on FrozenLake-v1 ===")

    env = gym.make("FrozenLake-v1", is_slippery=True)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    epsilon = epsilon_start
    rewards = []

    for episode in range(episodes):
        state, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Q-learning update rule
            best_future_q = np.max(q_table[next_state])
            current_q = q_table[state, action]

            q_table[state, action] = current_q + alpha * (
                reward + gamma * best_future_q - current_q
            )

            state = next_state
            total_reward += reward

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)

        if (episode + 1) % 1000 == 0:
            avg_reward = np.mean(rewards[-100:])
            print(f"Episode {episode + 1}: average reward over last 100 = {avg_reward:.3f}")

    env.close()

    print("\nFinal Q-table:")
    print(q_table)
    print(f"Average reward over last 100 episodes: {np.mean(rewards[-100:]):.3f}")

    # Plot moving average reward
    window = 100
    moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")

    plt.figure(figsize=(8, 5))
    plt.plot(moving_avg)
    plt.title("Q-learning on FrozenLake: moving average reward")
    plt.xlabel("Episode")
    plt.ylabel("Average reward over 100 episodes")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("q_learning_frozenlake_results.png", dpi=200)
    plt.show()

    return q_table, rewards



# Section B - PPO

def train_ppo(total_timesteps=50_000):

    print("\n=== Training PPO agent on CartPole-v1 ===")

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.evaluation import evaluate_policy
    except Exception as error:
        print("\nCould not import Stable-Baselines3 or PyTorch.")
        print("Your Q-learning result is still valid, but PPO needs these packages.")
        print("\nRecommended fix:")
        print("    conda create -n rl-gym python=3.11 -y")
        print("    conda activate rl-gym")
        print("    pip install gymnasium matplotlib numpy")
        print("    pip install torch torchvision torchaudio")
        print('    pip install "stable-baselines3[extra]"')
        print("\nOriginal error:")
        print(error)
        return None

    env = gym.make("CartPole-v1")

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
    )

    model.learn(total_timesteps=total_timesteps)

    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=10,
        deterministic=True,
    )

    print(f"\nPPO mean reward over 10 evaluation episodes: {mean_reward:.2f} +/- {std_reward:.2f}")

    model.save("ppo_cartpole_model")
    print("Saved PPO model as: ppo_cartpole_model.zip")

    env.close()
    return model



# Main program
def main():
    print("Python version:", sys.version)

    # Q-learning does not require PyTorch or Stable-Baselines3.
    train_q_learning()

    # PPO requires Stable-Baselines3 and PyTorch.
    # If this fails, Q-learning results are still produced.
    try:
        train_ppo()
    except BaseException as error:
        print("\nPPO section failed unexpectedly.")
        print("This usually means PyTorch or Stable-Baselines3 is not installed correctly.")
        print("Try running from a fresh Python 3.11 conda environment.")
        print("\nError details:")
        traceback.print_exc()


if __name__ == "__main__":
    main()
