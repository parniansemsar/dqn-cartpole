import torch
import torch.nn as nn

class QNetwork(nn.Module):
    """ A small feedforward network that maps a CartPole state (4 numbers) 
    to Q-values for each possible action (2 numbers). """

    def __init__(self, state_size=4, action_size=2, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, state):
        return self.net(state)
    

## temporary 
if __name__ == "__main__":
    net = QNetwork()
    dummy_input = torch.rand(1,4)  # fake a CartPole state (4 numbers)
    output = net(dummy_input)
    print(output)   # should print 2 numbers, the Q-values for each action 