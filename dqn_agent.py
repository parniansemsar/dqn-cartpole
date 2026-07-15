import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim

from model import QNetwork
from replay_buffer import ReplayBuffer

class DQNAgent:
    """ A Deep Q-Learning agent: chooses actions, stored experience,
    and learns by traiing a Q-netowkr against a slower-updating target network. """

    def __init__(self, state_size=4, action_size=2, lr=1e-3, gamma=0.99):
        self.action_size = action_size
        self.gamma = gamma    # how much future rewards matter vs immediate ones

        self.q_network = QNetwork(state_size, action_size)
        self.target_network = QNetwork(state_size, action_size)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.buffer = ReplayBuffer()

    def act(self, state, epsilon):
        """ Choose an action random (explore) or the network's best guess (exploit). """
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)   # add batch dimension
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return torch.argmax(q_values).item()
    
    def remember(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self, batch_size=64):
        """ Sample a batch of past experience and update the Q-network. """
        if len(self.buffer) < batch_size:
            return   # not enough experience yet
        
        batch = self.buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        # what the network currently preducts for the actions actually taken
        current_q = self.q_network(states).gather(1, actions)

        # what the target network says the best next move is worth
        with torch.no_grad():
            max_next_q = self.target_network(next_states).max(1, keepdim=True)[0]
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = nn.functional.mse_loss(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_network(self):
        """ Copy the current Q-network's weights into the target network. """
        self.target_network.load_state_dict(self.q_network.state_dict())
