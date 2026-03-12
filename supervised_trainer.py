import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class SupervisedTrainer:
    """Supervised trainer - efficient GPU/CPU support."""
    
    def __init__(self, model, lr):
        self.lr = lr
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        
        # GPU Support - automatically use GPU if available
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model.to(self.device)
        
        # Minimal device info
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("CPU mode")

    def train(self, states, actions, rewards):
        """Efficient training step."""
        # Efficient tensor ops
        states_t = torch.tensor(
            np.array(states), dtype=torch.float
        ).to(self.device)
        actions_t = torch.tensor(
            actions, dtype=torch.long
        ).to(self.device)
        rewards_t = torch.tensor(
            rewards, dtype=torch.float
        ).to(self.device)

        pred = self.model(states_t)
        target = pred.clone()
        
        # Vectorized would be faster but this is clearer
        for idx in range(len(rewards)):
            target[idx][actions_t[idx]] = rewards_t[idx]

        self.optimizer.zero_grad()
        loss = self.criterion(pred, target)
        loss.backward()
        self.optimizer.step()
        return loss.item()


class DataCollector:
    """
    Data Collector for Endless Runner

    This class is responsible for collecting game states, actions, and rewards
    during gameplay. It stores this data in memory and can be used to create
    a dataset for supervised training.
    """
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []

    def record(self, state, action, reward):
        """
        Record a single experience (state, action, reward).
        
        Args:
            state: Current game state (numpy array)
            action: Action taken (0 or 1)
            reward: Reward received
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)

    def get_dataset(self):
        """Retrieve the collected dataset as numpy arrays."""
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards)
        )


if __name__ == "__main__":
    from supervised_agent import SupervisedAgent

    agent = SupervisedAgent()
    print("Supervised trainer module loaded successfully!")
    print(f"Device: {agent.trainer.device}")
