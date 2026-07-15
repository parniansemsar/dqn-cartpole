import gymnasium as gym
import torch
import matplotlib.pyplot as plt

from dqn_agent import DQNAgent

EPISODES = 400
TARGET_UPDATE_EVERY = 10   # episodes between target network syncs
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995      # multiply epsilon by this after every episode

def train():
    """ Train a DQN agent on CartPole-v1 and return the trained agent
    and the list of total reward per episode. """
    env = gym.make("CartPole-v1")
    agent = DQNAgent(state_size=4, action_size=2)

    epsilon = EPSILON_START
    episode_rewards = []

    for episode in range(EPISODES):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.remember(state, action, reward, next_state, done)
            agent.learn()

            state = next_state
            total_reward += reward

        episode_rewards.append(total_reward)
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        if episode % TARGET_UPDATE_EVERY == 0:
            agent.update_target_network()

        if episode % 20 == 0:
            print(f"Episode {episode}, reward: {total_reward}, epsilon: {epsilon:.3f}")

    env.close()
    torch.save(agent.q_network.state_dict(), "cartpole_model.pt")
    return agent, episode_rewards

def plot_rewards(episode_rewards):
    """ Plot total reward per episode to visualize learning progress. """
    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("DQN Training on CartPole-v1")
    plt.savefig("reward_curve.png")
    plt.show()


if __name__ == "__main__":
    agent, episode_rewards = train()
    plot_rewards(episode_rewards)
    print("Training complete. Model saved to cartpole_model.pt")
    