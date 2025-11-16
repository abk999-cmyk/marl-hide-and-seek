"""PPO (Proximal Policy Optimization) Agent Implementation.

Implements the PPO algorithm with:
- Experience buffer for rollout storage
- GAE (Generalized Advantage Estimation)
- Clipped objective for policy updates
- Value function learning
- Multi-agent support with parameter sharing
"""

from typing import Dict, List, Tuple, Optional, Any
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import defaultdict
import logging

from .network_architectures import ActorCritic, create_actor_critic


class RolloutBuffer:
    """Buffer for storing rollout experiences."""
    
    def __init__(self, buffer_size: int, observation_shape: Tuple, action_dim: int, device: str = 'cpu'):
        """Initialize rollout buffer.
        
        Args:
            buffer_size: Maximum buffer size
            observation_shape: Shape of observations
            action_dim: Dimension of action space
            device: Device for tensors
        """
        self.buffer_size = buffer_size
        self.observation_shape = observation_shape
        self.action_dim = action_dim
        self.device = device
        
        # Storage
        self.observations = torch.zeros((buffer_size, *observation_shape), device=device)
        self.actions = torch.zeros((buffer_size, action_dim), device=device)
        self.rewards = torch.zeros(buffer_size, device=device)
        self.values = torch.zeros(buffer_size, device=device)
        self.log_probs = torch.zeros(buffer_size, device=device)
        self.dones = torch.zeros(buffer_size, device=device)
        self.advantages = torch.zeros(buffer_size, device=device)
        self.returns = torch.zeros(buffer_size, device=device)
        
        # Pointer
        self.ptr = 0
        self.full = False
        
    def add(self, 
            observation: torch.Tensor,
            action: torch.Tensor,
            reward: float,
            value: float,
            log_prob: float,
            done: bool):
        """Add experience to buffer.
        
        Args:
            observation: Observation tensor
            action: Action tensor
            reward: Reward value
            value: Value estimate
            log_prob: Log probability of action
            done: Done flag
        """
        idx = self.ptr % self.buffer_size
        
        self.observations[idx] = observation
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.values[idx] = value
        self.log_probs[idx] = log_prob
        self.dones[idx] = done
        
        self.ptr += 1
        if self.ptr >= self.buffer_size:
            self.full = True
    
    def compute_returns_and_advantages(self, 
                                      last_value: float,
                                      gamma: float = 0.99,
                                      gae_lambda: float = 0.95):
        """Compute returns and advantages using GAE.
        
        Args:
            last_value: Value estimate for last state
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        size = self.buffer_size if self.full else self.ptr
        
        last_gae_lam = 0
        for t in reversed(range(size)):
            if t == size - 1:
                next_value = last_value
                next_non_terminal = 1.0 - self.dones[t]
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t]
            
            # TD error
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            
            # GAE
            self.advantages[t] = last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        
        # Returns = advantages + values
        self.returns = self.advantages + self.values
        
        # Normalize advantages
        size = self.buffer_size if self.full else self.ptr
        adv_mean = self.advantages[:size].mean()
        adv_std = self.advantages[:size].std() + 1e-8
        self.advantages[:size] = (self.advantages[:size] - adv_mean) / adv_std
    
    def get(self) -> Dict[str, torch.Tensor]:
        """Get all data from buffer.
        
        Returns:
            Dictionary of tensors
        """
        size = self.buffer_size if self.full else self.ptr
        
        return {
            'observations': self.observations[:size],
            'actions': self.actions[:size],
            'rewards': self.rewards[:size],
            'values': self.values[:size],
            'log_probs': self.log_probs[:size],
            'dones': self.dones[:size],
            'advantages': self.advantages[:size],
            'returns': self.returns[:size],
        }
    
    def clear(self):
        """Clear buffer."""
        self.ptr = 0
        self.full = False


class PPOAgent:
    """PPO agent for multi-agent hide and seek."""
    
    def __init__(self,
                 observation_space,
                 action_space,
                 config: Optional[Dict] = None,
                 device: str = 'auto'):
        """Initialize PPO agent.
        
        Args:
            observation_space: Gymnasium observation space
            action_space: Gymnasium action space
            config: Configuration dictionary
            device: Device for training ('cpu', 'cuda', 'mps', or 'auto')
        """
        self.config = config or {}
        
        # Device setup
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device
        
        logging.info(f"PPO Agent using device: {self.device}")
        
        # Hyperparameters
        self.learning_rate = self.config.get('learning_rate', 3e-4)
        self.gamma = self.config.get('gamma', 0.99)
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.clip_range = self.config.get('clip_range', 0.2)
        self.clip_range_vf = self.config.get('clip_range_vf', None)
        self.entropy_coef = self.config.get('entropy_coef', 0.01)
        self.value_coef = self.config.get('value_coef', 0.5)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)
        self.n_epochs = self.config.get('n_epochs', 10)
        self.batch_size = self.config.get('batch_size', 64)
        
        # Determine actual observation dimension by sampling
        # This handles complex spaces properly
        try:
            sample_obs = observation_space.sample()
            flat_obs = self._process_observation(sample_obs)
            actual_input_dim = flat_obs.shape[0]
            logging.info(f"Detected observation dimension: {actual_input_dim}")
        except:
            actual_input_dim = 64  # Fallback
            logging.warning("Could not detect observation dimension, using default: 64")
        
        # Create actor-critic network
        network_config = self.config.get('network', {}).copy()
        
        # Put input_dim in the encoder_config where it's expected
        if 'encoder_config' not in network_config:
            network_config['encoder_config'] = {}
        network_config['encoder_config']['input_dim'] = actual_input_dim
        
        self.actor_critic = create_actor_critic(
            observation_space,
            action_space,
            config=network_config
        ).to(self.device)
        
        # Optimizer
        optimizer_config = self.config.get('optimizer', {})
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(),
            lr=self.learning_rate,
            eps=optimizer_config.get('eps', 1e-5)
        )
        
        # Learning rate scheduler
        self.lr_schedule = self.config.get('learning_rate_schedule', 'constant')
        if self.lr_schedule == 'linear':
            total_timesteps = self.config.get('total_timesteps', 50000000)
            self.lr_scheduler = optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.config.get('lr_min', 1e-5) / self.learning_rate,
                total_iters=total_timesteps
            )
        else:
            self.lr_scheduler = None
        
        # Rollout buffer
        self.buffer_size = self.config.get('n_steps', 2048)
        self.rollout_buffer: Optional[RolloutBuffer] = None
        
        # Training stats
        self.n_updates = 0
        
        logging.info("PPO Agent initialized successfully")
    
    def select_action(self, 
                     observation: torch.Tensor,
                     deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select action from policy.
        
        Args:
            observation: Observation tensor
            deterministic: Whether to use deterministic policy
            
        Returns:
            Tuple of (action, value, log_prob)
        """
        with torch.no_grad():
            observation = observation.to(self.device)
            action, value, log_prob = self.actor_critic.get_action(observation, deterministic)
        
        return action, value, log_prob
    
    def collect_rollouts(self,
                        env,
                        n_steps: int,
                        callback=None) -> RolloutBuffer:
        """Collect rollouts from environment.
        
        Args:
            env: Environment to collect from
            n_steps: Number of steps to collect
            callback: Optional callback function
            
        Returns:
            RolloutBuffer with collected experiences
        """
        # Initialize buffer if needed
        if self.rollout_buffer is None:
            # Get observation shape by processing a sample observation
            obs, _ = env.reset()
            # Process through our observation pipeline to get the flattened shape
            obs_tensor = self._process_observation(obs)
            obs_shape = (obs_tensor.shape[0],)  # Get flattened dimension
            action_dim = 3  # Simplified: velocity control only
            
            logging.info(f"Initializing rollout buffer with obs_shape={obs_shape}, action_dim={action_dim}")
            
            self.rollout_buffer = RolloutBuffer(
                n_steps,
                obs_shape,
                action_dim,
                device=self.device
            )
        
        self.rollout_buffer.clear()
        
        # Reset environment
        obs, info = env.reset()
        episode_rewards = []
        episode_lengths = []
        current_episode_reward = 0
        current_episode_length = 0
        
        for step in range(n_steps):
            # Select action
            obs_tensor = self._process_observation(obs)
            action, value, log_prob = self.select_action(obs_tensor, deterministic=False)
            
            # Step environment
            action_dict = self._process_action(action)
            next_obs, rewards, terminated, truncated, info = env.step(action_dict)
            
            # Process rewards (sum across all agents)
            reward = self._process_rewards(rewards)
            
            # Store in buffer
            self.rollout_buffer.add(
                obs_tensor,
                action,
                reward,
                value.item(),
                log_prob.item(),
                terminated or truncated
            )
            
            # Update tracking
            current_episode_reward += reward
            current_episode_length += 1
            
            # Handle episode end
            if terminated or truncated:
                episode_rewards.append(current_episode_reward)
                episode_lengths.append(current_episode_length)
                current_episode_reward = 0
                current_episode_length = 0
                obs, info = env.reset()
            else:
                obs = next_obs
            
            # Callback
            if callback is not None:
                callback(step, obs, rewards, terminated, truncated, info)
        
        # Compute returns and advantages
        last_obs_tensor = self._process_observation(obs)
        with torch.no_grad():
            _, last_value, _ = self.select_action(last_obs_tensor, deterministic=False)
        
        self.rollout_buffer.compute_returns_and_advantages(
            last_value.item(),
            self.gamma,
            self.gae_lambda
        )
        
        return self.rollout_buffer
    
    def train(self, rollout_buffer: RolloutBuffer) -> Dict[str, float]:
        """Train policy using collected rollouts.
        
        Args:
            rollout_buffer: Buffer with collected experiences
            
        Returns:
            Dictionary of training statistics
        """
        # Get data from buffer
        data = rollout_buffer.get()
        
        # Training statistics
        policy_losses = []
        value_losses = []
        entropies = []
        kl_divs = []
        clip_fractions = []
        
        # Multiple epochs over the data
        for epoch in range(self.n_epochs):
            # Generate random mini-batches
            indices = torch.randperm(len(data['observations']), device=self.device)
            
            for start_idx in range(0, len(data['observations']), self.batch_size):
                end_idx = start_idx + self.batch_size
                batch_indices = indices[start_idx:end_idx]
                
                # Extract batch
                batch_obs = data['observations'][batch_indices]
                batch_actions = data['actions'][batch_indices]
                batch_old_log_probs = data['log_probs'][batch_indices]
                batch_advantages = data['advantages'][batch_indices]
                batch_returns = data['returns'][batch_indices]
                batch_old_values = data['values'][batch_indices]
                
                # Evaluate actions
                values, log_probs, entropy = self.actor_critic.evaluate(batch_obs, batch_actions)
                
                # Policy loss (PPO clipped objective)
                ratio = torch.exp(log_probs - batch_old_log_probs)
                policy_loss_1 = batch_advantages * ratio
                policy_loss_2 = batch_advantages * torch.clamp(
                    ratio,
                    1.0 - self.clip_range,
                    1.0 + self.clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                
                # Value loss
                if self.clip_range_vf is not None:
                    values_clipped = batch_old_values + torch.clamp(
                        values - batch_old_values,
                        -self.clip_range_vf,
                        self.clip_range_vf
                    )
                    value_loss_1 = (values - batch_returns).pow(2)
                    value_loss_2 = (values_clipped - batch_returns).pow(2)
                    value_loss = torch.max(value_loss_1, value_loss_2).mean()
                else:
                    value_loss = (values - batch_returns).pow(2).mean()
                
                # Entropy loss
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )
                
                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Track statistics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
                
                # KL divergence (approximate)
                with torch.no_grad():
                    kl_div = (batch_old_log_probs - log_probs).mean()
                    kl_divs.append(kl_div.item())
                    
                    # Clip fraction
                    clip_fraction = ((ratio - 1.0).abs() > self.clip_range).float().mean()
                    clip_fractions.append(clip_fraction.item())
        
        # Update learning rate
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        
        self.n_updates += 1
        
        # Compute explained variance
        with torch.no_grad():
            explained_var = 1.0 - (data['returns'] - data['values']).var() / data['returns'].var()
        
        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
            'approx_kl': np.mean(kl_divs),
            'clipfrac': np.mean(clip_fractions),
            'explained_variance': explained_var.item(),
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'n_updates': self.n_updates,
        }
    
    def _process_observation(self, obs: Any) -> torch.Tensor:
        """Process observation into tensor.
        
        Args:
            obs: Raw observation from environment
            
        Returns:
            Processed observation tensor
        """
        # Handle multi-agent observations
        if isinstance(obs, dict):
            # For now, just use first agent's observation
            if 'hiders' in obs and len(obs['hiders']) > 0:
                obs = obs['hiders'][0]
            elif obs:
                obs = list(obs.values())[0]
        
        # Convert to tensor
        if isinstance(obs, dict):
            # Flatten dict observations in consistent order
            obs_list = []
            # Process in sorted key order for consistency
            for key in sorted(obs.keys()):
                value = obs[key]
                if isinstance(value, np.ndarray):
                    # Flatten completely
                    obs_list.append(value.reshape(-1))
                elif isinstance(value, (list, tuple)):
                    obs_list.append(np.array(value).reshape(-1))
                elif isinstance(value, (int, float)):
                    obs_list.append(np.array([value]))
                else:
                    try:
                        obs_list.append(np.array(value).reshape(-1))
                    except:
                        continue  # Skip if can't convert
            
            if obs_list:
                obs = np.concatenate(obs_list)
            else:
                obs = np.zeros(64)  # Fallback
        
        # Ensure it's a numpy array
        if not isinstance(obs, np.ndarray):
            obs = np.array(obs)
        
        # Ensure 1D
        obs = obs.reshape(-1)
        
        if not isinstance(obs, torch.Tensor):
            obs = torch.FloatTensor(obs)
        
        return obs.to(self.device)
    
    def _process_action(self, action: torch.Tensor) -> Dict:
        """Process action tensor into environment format.
        
        Args:
            action: Action tensor from policy
            
        Returns:
            Action dictionary for environment
        """
        action_np = action.cpu().numpy()
        
        # Create action dict for multi-agent environment
        # For now, apply same action to all agents (simplified)
        return {
            'hiders': [
                {'velocity': action_np, 'interaction': 0}
                for _ in range(2)  # Assumes 2v2
            ],
            'seekers': [
                {'velocity': action_np, 'interaction': 0}
                for _ in range(2)
            ]
        }
    
    def _process_rewards(self, rewards: Any) -> float:
        """Process rewards into single scalar.
        
        Args:
            rewards: Rewards from environment
            
        Returns:
            Scalar reward
        """
        if isinstance(rewards, dict):
            # Sum rewards across all agents
            total_reward = 0
            for team_rewards in rewards.values():
                if isinstance(team_rewards, list):
                    total_reward += sum(team_rewards)
                else:
                    total_reward += team_rewards
            return total_reward
        return float(rewards)
    
    def save(self, path: str):
        """Save agent to file.
        
        Args:
            path: Path to save file
        """
        torch.save({
            'actor_critic_state_dict': self.actor_critic.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'n_updates': self.n_updates,
        }, path)
        logging.info(f"Agent saved to {path}")
    
    def load(self, path: str):
        """Load agent from file.
        
        Args:
            path: Path to load file
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint['actor_critic_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.n_updates = checkpoint.get('n_updates', 0)
        logging.info(f"Agent loaded from {path}")

