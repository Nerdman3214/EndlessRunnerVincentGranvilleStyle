"""
Deep Q-Learning Agent for Endless Runner
Vincent Granville style: efficient, minimal, universal.
"""

import pygame
import torch
import random
import numpy as np
from collections import deque
from game import Game
from model import Linear_QNet, QTrainer
from helper import plot

# Hyperparameters - tuned for performance
MAX_MEMORY = 100_000
BATCH_SIZE = 2000
LR = 0.001


class Agent:
    """
    DQN Agent: learns via experience replay and epsilon-greedy.
    State: 6 features | Actions: 2 (jump/no-jump)
    """
    
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.95  # Discount factor
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.memory = deque(maxlen=MAX_MEMORY)
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        # 6 inputs → 512 hidden → 2 outputs
        self.model = Linear_QNet(6, 512, 2).to(self.device)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        
        print(f"Agent ready | Memory: {MAX_MEMORY:,} | Batch: {BATCH_SIZE:,}")

    def get_state(self, game):
        """Compatibility method - use game.get_state() directly."""
        return game.get_state()

    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Train on batch of experiences (experience replay)."""
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        """Train on single recent experience (immediate feedback)."""
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        """Epsilon-greedy action selection."""
        # Exploration decays: 100% → 1% minimum
        epsilon_value = max(
            self.epsilon_min,
            1.0 * (self.epsilon_decay ** self.n_games)
        )
        
        # Random action or model prediction
        if random.random() < epsilon_value:
            move = random.randint(0, 1)
        else:
            device = next(self.model.parameters()).device
            state_tensor = torch.tensor(state, dtype=torch.float).to(device)
            prediction = self.model(state_tensor)
            move = torch.argmax(prediction).item()
        
        return move


def train():
    """Main training loop - agent learns through gameplay."""
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    best_score = 0
    
    game = Game(use_display=True)  # False for faster CPU training
    agent = Agent()
    
    print("\n" + "="*60)
    print("TRAINING STARTED")
    print("="*60)
    print("Press Ctrl+C to stop\n")
    
    try:
        while True:
            # Reset game for new episode
            game.reset_game()
            state_old = game.get_state()
            
            episode_reward = 0
            
            # Game loop
            while True:
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return

                # Get action from agent
                action = agent.get_action(state_old)
                
                # Perform action in game
                reward, done, score = game.play_step(action)
                state_new = game.get_state()
                
                episode_reward += reward
                
                # Train on immediate experience
                agent.train_short_memory(
                    state_old, action, reward, state_new, done
                )
                
                # Remember this experience
                agent.remember(state_old, action, reward, state_new, done)
                
                # Update state
                state_old = state_new
                
                # Render game (optional - comment out for faster training)
                game.draw()
                game.clock.tick(60)  # 60 FPS
                
                # Check if game is over
                if done:
                    break
            
            # Game finished - train on batch of experiences
            agent.n_games += 1
            agent.train_long_memory()
            
            # Track and save best score
            if score > best_score:
                best_score = score
                agent.model.save('best_model.pth')
            
            # Update statistics
            total_score += score
            mean_score = total_score / agent.n_games
            plot_scores.append(score)
            plot_mean_scores.append(mean_score)
            
            # Display progress
            eps_val = agent.epsilon_min
            eps_calc = 1.0 * (agent.epsilon_decay ** agent.n_games)
            epsilon_display = max(eps_val, eps_calc)
            print(f'Game: {agent.n_games:4d} | '
                  f'Score: {score:5d} | '
                  f'Best: {best_score:5d} | '
                  f'Mean: {mean_score:6.1f} | '
                  f'Epsilon: {epsilon_display:.3f} | '
                  f'Memory: {len(agent.memory):6d}')
            
            # Plot progress (updates in real-time)
            plot(plot_scores, plot_mean_scores)
    
    except KeyboardInterrupt:
        print("\n\n" + "="*60)
        print("TRAINING INTERRUPTED")
        print("="*60)
        print(f"Games played: {agent.n_games}")
        print(f"Best score: {best_score}")
        print(f"Final mean score: {mean_score:.2f}")
        print("Model saved to: ./model/best_model.pth")
        print("="*60)


if __name__ == '__main__':
    train()
