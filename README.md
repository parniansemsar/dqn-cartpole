# DQN Cartpole Agent

A reinforcement learning agent that learns to balance a pole on a moving cart, trained from scratch using Deep Q-Leanring (DQN) - no pretrained models, no external APIs.

## What it does

The agent observes 4 continuous values describing the cart-pole system (position, valocity, pole angular velocity) and choose one of 2 actions (push left or right) at every timestep. It starts with no knowledge of the task and learns purely through trial and error, using:

- A small neural network (`model.py`) to approximate Q-values for each action
- A replay buffer (`replay_buffer.py`) to train on randomized past experience instead of highly correlated consecutive steps
- A target network to stabalize training against a slower-updating copy of itself
- Epsilon-greedy exploration that decays over training, shifting from random exploration to learn exploitation

## Results

Trained for 400 episodes. Reward (timesteps survived per episode, max 500) climbs from ~20-30 early on to consistently hitting the 500 cap by the final ~50 episodes.

![Reward curve](reward_curve.png)

## Project structure

- `model.py` - the Q-network (a small feedforward neural net)
- `replay_buffer.py` - stores and samples past experience
- `dqn_agent.py` - the DQN agent: action selection, learning step, target network
- `train.py` - runs the training loop, saves the trained model, plots results

## Running it

\`\`\`
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python3 train.py
\`\`\`

Produces `cartpole_model.pt` (trained weights) and `reward_curve.png` (learning curve).