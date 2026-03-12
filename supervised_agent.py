import torch
import numpy as np
from model import Linear_QNet
from supervised_trainer import SupervisedTrainer  # Fixed import


class SupervisedAgent:
    """
    Supervised Learning Agent for Endless Runner

    This agent learns to play the endless runner game using a supervised
    learning approach. It trains on a dataset of game states, actions, and
    rewards collected from gameplay.

    The agent uses a simple feedforward neural network to predict the best
    action (jump or don't jump) based on the current game state.
    """
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = Linear_QNet(6, 512, 2).to(self.device)
        self.trainer = SupervisedTrainer(self.model, lr=0.001)
        
        print("Supervised Agent initialized!")
        print("State size: 6, Action size: 2")
        print("Hidden layer: 512 neurons")

    def get_action(self, state):
        """
        Get action based on current state using the trained model.
        
        Args:
            state: Current game state (array of 6 features)
        
        Returns:
            action: 0 (don't jump) or 1 (jump)
        """
        state = torch.tensor(state, dtype=torch.float).to(self.device)
        with torch.no_grad():
            prediction = self.model(state)
        action = torch.argmax(prediction).item()
        return action
    
    def train_from_expert(self, states, actions, rewards, epochs=100, batch_size=128):
        """Train from expert gameplay - efficient batch processing."""
        best_accuracy = 0

        for epoch in range(epochs):
            loss = self.trainer.train(states, actions, rewards)
            if epoch % 10 == 0:
                # Efficient accuracy check
                with torch.no_grad():
                    states_t = torch.tensor(
                        states, dtype=torch.float
                    ).to(self.device)
                    pred = self.model(states_t)
                    pred_actions = torch.argmax(pred, dim=1).cpu().numpy()
                    accuracy = np.mean(pred_actions == actions)
                    best_accuracy = max(best_accuracy, accuracy)
                    msg = (f'Ep {epoch}/{epochs} | Loss: {loss:.4f} | '
                           f'Acc: {accuracy:.3f} | Best: {best_accuracy:.3f}')
                    print(msg)

    def get_state(self, game):
        return game.get_state()


if __name__ == "__main__":
    # Example usage
    agent = SupervisedAgent()
    # Load your dataset of states, actions, rewards here
    # states, actions, rewards = load_dataset()
    # agent.train_from_expert(states, actions, rewards)
    params = sum(p.numel() for p in agent.model.parameters())
    print(f"Total model parameters: {params:,}")
