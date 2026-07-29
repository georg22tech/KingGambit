
import copy
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

class Linear_QNet(nn.Module):
    def __init__(self, input, hidden_layers, output):
        super().__init__()
        layer_sizes = [input] + list(hidden_layers) + [output]
        self.layers = nn.ModuleList(
            nn.Linear(layer_sizes[idx], layer_sizes[idx + 1])
            for idx in range(len(layer_sizes) - 1)
        )

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        return x

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class QTrainer:
    def __init__(self, model, lr, gamma, device, target_update_interval=500):
        self.device = device
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.target_model = copy.deepcopy(model).to(device)
        self.target_model.eval()
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.SmoothL1Loss()
        self.target_update_interval = target_update_interval
        self.training_steps = 0

    def _finish_step(self):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.training_steps += 1
        if self.training_steps % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def train_step(self, state, action, reward, next_state, done):
        # Move all tensors to GPU
        state = torch.tensor(state, dtype=torch.float, device=self.device)
        next_state = torch.tensor(next_state, dtype=torch.float, device=self.device)
        action = torch.tensor(action, dtype=torch.long, device=self.device)
        reward = torch.tensor(reward, dtype=torch.float, device=self.device)
        
        # Handle single sample vs batch
        if len(state.shape) == 1:
            # Convert single sample to batch of 1
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # 1: Get predicted Q values with current state
        pred = self.model(state)

        # 2: Calculate target Q values
        target = pred.detach().clone()
        
        with torch.no_grad():  # No gradients needed for target calculation
            next_q_values = self.target_model(next_state)
            
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                Q_new = reward[idx] + self.gamma * torch.max(next_q_values[idx])
                
            target[idx][action[idx].item()] = Q_new

        # 3: Backpropagation
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()
        self._finish_step()

        return loss.item()  # Return loss for monitoring
    
    def train_step_vectorized(self, states, actions, rewards, next_states, dones):
        """Vectorized training step for batch processing"""
        # Convert to tensors and move to GPU
        states = torch.tensor(np.array(states), dtype=torch.float, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float, device=self.device)
        dones = torch.tensor(dones, dtype=torch.bool, device=self.device)

        # Get current Q values
        current_q_values = self.model(states)
        
        # Get next Q values
        with torch.no_grad():
            next_q_values = self.target_model(next_states)
            max_next_q_values = torch.max(next_q_values, dim=1)[0]
        
        # Calculate target Q values vectorized
        target_q_values = rewards + (self.gamma * max_next_q_values * (~dones))
        
        # Get Q values for the actions that were taken
        current_q_values_for_actions = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Calculate loss
        loss = self.criterion(current_q_values_for_actions, target_q_values)
        
        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self._finish_step()
        
        return loss.item()


