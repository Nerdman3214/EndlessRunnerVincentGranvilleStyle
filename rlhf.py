import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
from collections import deque
from datetime import datetime
import os


class RewardModel(nn.Module):
    """
    Reward Model for RLHF - predicts rewards from states+actions.
    Lightweight design for efficiency on any hardware.
    """
    
    def __init__(self, input_size=8, hidden_size=256, output_size=1):
        super(RewardModel, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, output_size)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
        
        # Minimal logging for efficiency
        if hidden_size > 128:
            print(f"RewardModel: {input_size}→{hidden_size}→{output_size}")

    def forward(self, x):
        x = torch.relu(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = self.linear3(x)  # No activation on output (reward can be any real number)
        return x
    
class HumanFeedbackCollector:
    """Collects human feedback - minimal memory, maximum efficiency."""
    
    def __init__(self, save_dir='./human_feedback'):
        self.feedback_buffer = []  # Fixed typo: feeback → feedback
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.current_trajectory = []
        self.feedback_queue = deque(maxlen=20)

    def record_step(self, state, action, reward, done, next_state):
        self.current_trajectory.append((state, action, reward, done, next_state))

    def add_feedback(self, feedback, recent_steps=5):
        # Simple feedback mapping - efficient and clear
        feedback_map = {'good': 1.0, 'bad': -1.0, 'neutral': 0.0}
        feedback_value = feedback_map.get(feedback, 0.0)  # Fixed: removed .type

        if len(self.current_trajectory) > 0:
            # Apply feedback to recent steps
            start_idx = max(0, len(self.current_trajectory) - recent_steps)
            for i in range(start_idx, len(self.current_trajectory)):
                step = self.current_trajectory[i]
                self.feedback_buffer.append((step[0], step[1], feedback_value))  # Fixed typo
            
            # Store most recent for quick access
            last_step = self.current_trajectory[-1]
            self.feedback_queue.append((last_step[0], last_step[1], feedback_value))
       
    def end_trajectory(self):
        self.current_trajectory = []

    def save_feedback(self, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'human_feedback_{timestamp}.pkl'
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(self.feedback_buffer, f)  # Fixed typo
        print(f"Saved {len(self.feedback_buffer)} entries → {filepath}")
        return filepath
    
    def load_feedback(self, filepath):
        filepath = os.path.join(self.save_dir, filepath)
        with open(filepath, 'rb') as f:
            self.feedback_buffer = pickle.load(f)  # Fixed typo
        print(f"Loaded {len(self.feedback_buffer)} entries ← {filepath}")
        return self.feedback_buffer
    
    def get_dataset(self):
        if len(self.feedback_buffer) == 0:  # Fixed typo
            return None, None, None
        # Efficient array creation
        states = np.array([entry[0] for entry in self.feedback_buffer])
        actions = np.array([entry[1] for entry in self.feedback_buffer])
        rewards = np.array([entry[2] for entry in self.feedback_buffer])
        return states, actions, rewards
    
class RewardModelTrainer:
    """Efficient trainer - works on CPU or GPU seamlessly."""
    
    def __init__(self, model, lr=0.001):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.device = model.device
        print(f"Trainer ready: lr={lr}, device={self.device}")

    def train_step(self, states, actions, rewards):
        # Efficient tensor ops - minimal overhead
        states_t = torch.tensor(states, dtype=torch.float).to(self.device)
        actions_t = torch.tensor(actions, dtype=torch.float).unsqueeze(1).to(self.device)
        inputs = torch.cat((states_t, actions_t), dim=1)
        target_rewards = torch.tensor(rewards, dtype=torch.float).unsqueeze(1).to(self.device)

        predictions = self.model(inputs)
        loss = self.criterion(predictions, target_rewards)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

    def train(self, states, actions, rewards, epochs=100, batch_size=64):
        dataset_size = len(states)
        best_loss = float('inf')
        num_batches = max(1, dataset_size // batch_size)

        for epoch in range(epochs):
            # Shuffle data each epoch
            perm = np.random.permutation(dataset_size)
            states_s = states[perm]
            actions_s = actions[perm]
            rewards_s = rewards[perm]

            epoch_loss = 0
            for i in range(0, dataset_size, batch_size):
                # Mini-batch processing
                b_states = torch.tensor(states_s[i:i+batch_size], dtype=torch.float).to(self.device)
                b_actions = torch.tensor(actions_s[i:i+batch_size], dtype=torch.float).to(self.device)
                b_rewards = torch.tensor(rewards_s[i:i+batch_size], dtype=torch.float).to(self.device)

                inputs = torch.cat((b_states, b_actions.unsqueeze(1)), dim=1)
                predictions = self.model(inputs).squeeze()
                loss = self.criterion(predictions, b_rewards)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / num_batches
            best_loss = min(best_loss, avg_loss)
            if epoch % 10 == 0:  # Less verbose logging
                print(f'Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Best: {best_loss:.4f}')

class RLHFAgent:
    """RLHF Agent - learns from human feedback efficiently."""
    
    def __init__(self, base_agent, use_reward_model=True):
        self.base_agent = base_agent
        self.use_reward_model = use_reward_model

        self.device = base_agent.device
        # Fixed: state_size should be 7 (6 state + 1 action)
        self.reward_model = RewardModel(input_size=7, hidden_size=128).to(self.device)
        self.reward_trainer = RewardModelTrainer(self.reward_model, lr=0.001)

        self.feedback_collector = HumanFeedbackCollector()

        self.human_reward_weight = 0.3
        self.feedback_enabled = False

    def enable_feedback_mode(self):
        self.feedback_enabled = True
        print("Human feedback mode enabled. Please provide feedback on the agent's actions.")

    def disable_feedback_mode(self):
        self.feedback_enabled = False
        print("Human feedback mode disabled. Agent will rely on learned reward model.")

    def get_augmented_reward(self, state, action, env_reward):
        if self.use_reward_model:
            input_tensor = torch.cat((torch.tensor(state, dtype=torch.float).to(self.device), 
                                      torch.tensor([action], dtype=torch.float).to(self.device)))
            with torch.no_grad():
                predicted_reward = self.reward_model(input_tensor.unsqueeze(0)).item()
            augmented_reward = (1 - self.human_reward_weight) * env_reward + self.human_reward_weight * predicted_reward
            return augmented_reward
        else:
            return env_reward
        
    def train_from_feedback(self, epochs=50, batch_size=32):
        """Train reward model from collected feedback."""
        states, actions, rewards = self.feedback_collector.get_dataset()
        if states is not None:
            self.reward_trainer.train(
                states, actions, rewards, epochs=epochs, batch_size=batch_size
            )
            return True
        else:
            print("No human feedback data available for training.")
            return False

    def save_reward_model(self, filename=None):
        if filename is None:
            filename = 'reward_model.pth'
        save_path = os.path.join('./model', filename)
        os.makedirs('./model', exist_ok=True)
        torch.save(self.reward_model.state_dict(), save_path)
        print(f"Reward model → {save_path}")

    def load_reward_model(self, filename='reward_model.pth'):
        load_path = os.path.join('./model', filename)
        self.reward_model.load_state_dict(torch.load(load_path))
        self.reward_model.eval()
        print(f"Reward model ← {load_path}")

    def get_stats(self):
        """Get RLHF statistics."""
        fb_data = self.feedback_collector.get_dataset()
        num_feedback = len(self.feedback_collector.feedback_buffer)

        if fb_data[0] is not None:
            num_good = np.sum(fb_data[2] > 0)
            num_bad = np.sum(fb_data[2] < 0)
            num_neutral = np.sum(fb_data[2] == 0)
        else:
            num_good = num_bad = num_neutral = 0

        return {
            'total_feedback': num_feedback,
            'good': num_good,
            'bad': num_bad,
            'neutral': num_neutral,
            'feedback_mode': self.feedback_enabled,
            'reward_weight': self.human_reward_weight
        }


if __name__ == "__main__":
    # Example usage
    print("RLHF Module for Snake AI")
    print("=" * 60)

    # Create dummy agent for testing
    from agent import Agent

    agent = Agent()
    rlhf_agent = RLHFAgent(agent)

    print("\n✓ RLHF Agent initialized successfully!")
    print(f"  Device: {rlhf_agent.device}")
    print(f"  Reward Model Parameters: "
          f"{sum(p.numel() for p in rlhf_agent.reward_model.parameters())}")

    stats = rlhf_agent.get_stats()
    print(f"\n  Feedback Stats: {stats}")

        

    
        
