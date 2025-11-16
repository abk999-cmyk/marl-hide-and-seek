"""Metrics tracking and computation for training evaluation."""

from typing import Dict, List, Optional, Deque, Any
from collections import deque, defaultdict
import numpy as np
import time


class MetricsTracker:
    """Track and compute training metrics over time."""
    
    def __init__(self, window_size: int = 100):
        """Initialize metrics tracker.
        
        Args:
            window_size: Window size for moving averages
        """
        self.window_size = window_size
        
        # Episode metrics
        self.episode_rewards: Deque[float] = deque(maxlen=window_size)
        self.episode_lengths: Deque[int] = deque(maxlen=window_size)
        self.hider_wins: Deque[bool] = deque(maxlen=window_size)
        self.seeker_wins: Deque[bool] = deque(maxlen=window_size)
        self.catch_times: List[float] = []
        
        # Training metrics
        self.policy_losses: Deque[float] = deque(maxlen=window_size)
        self.value_losses: Deque[float] = deque(maxlen=window_size)
        self.entropies: Deque[float] = deque(maxlen=window_size)
        
        # Performance metrics
        self.fps_history: Deque[float] = deque(maxlen=100)
        self.timesteps_per_sec: Deque[float] = deque(maxlen=100)
        
        # Emergent behavior tracking
        self.object_interactions: defaultdict = defaultdict(int)
        self.coordination_events: int = 0
        
        # Timing
        self.start_time = time.time()
        self.last_update_time = self.start_time
        
        # Counters
        self.total_episodes = 0
        self.total_timesteps = 0
    
    def record_episode(self, 
                      total_reward: float,
                      length: int,
                      hider_won: bool,
                      seeker_won: bool,
                      catch_times: Optional[List[float]] = None):
        """Record episode statistics.
        
        Args:
            total_reward: Total episode reward
            length: Episode length in timesteps
            hider_won: Whether hiders won
            seeker_won: Whether seekers won
            catch_times: List of catch times
        """
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(length)
        self.hider_wins.append(hider_won)
        self.seeker_wins.append(seeker_won)
        
        if catch_times:
            self.catch_times.extend(catch_times)
        
        self.total_episodes += 1
        self.total_timesteps += length
    
    def record_training_step(self,
                           policy_loss: float,
                           value_loss: float,
                           entropy: float):
        """Record training step metrics.
        
        Args:
            policy_loss: Policy loss value
            value_loss: Value function loss
            entropy: Policy entropy
        """
        self.policy_losses.append(policy_loss)
        self.value_losses.append(value_loss)
        self.entropies.append(entropy)
    
    def record_performance(self, timesteps: int, elapsed_time: float):
        """Record performance metrics.
        
        Args:
            timesteps: Number of timesteps executed
            elapsed_time: Time elapsed in seconds
        """
        if elapsed_time > 0:
            fps = timesteps / elapsed_time
            self.fps_history.append(fps)
            self.timesteps_per_sec.append(timesteps / elapsed_time)
    
    def record_object_interaction(self, interaction_type: str):
        """Record object interaction event.
        
        Args:
            interaction_type: Type of interaction (grab, move, lock, etc.)
        """
        self.object_interactions[interaction_type] += 1
    
    def record_coordination_event(self):
        """Record team coordination event."""
        self.coordination_events += 1
    
    def get_episode_stats(self) -> Dict[str, float]:
        """Get episode statistics.
        
        Returns:
            Dictionary of episode metrics
        """
        if not self.episode_rewards:
            return {}
        
        return {
            'mean_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'min_reward': np.min(self.episode_rewards),
            'max_reward': np.max(self.episode_rewards),
            'mean_length': np.mean(self.episode_lengths),
            'std_length': np.std(self.episode_lengths),
        }
    
    def get_win_rates(self) -> Dict[str, float]:
        """Get win rates for each team.
        
        Returns:
            Dictionary with win rates
        """
        if not self.hider_wins:
            return {'hider_win_rate': 0.0, 'seeker_win_rate': 0.0}
        
        return {
            'hider_win_rate': sum(self.hider_wins) / len(self.hider_wins),
            'seeker_win_rate': sum(self.seeker_wins) / len(self.seeker_wins),
        }
    
    def get_catch_stats(self) -> Dict[str, float]:
        """Get catch statistics.
        
        Returns:
            Dictionary with catch metrics
        """
        if not self.catch_times:
            return {'avg_catch_time': 0.0, 'std_catch_time': 0.0}
        
        return {
            'avg_catch_time': np.mean(self.catch_times),
            'std_catch_time': np.std(self.catch_times),
            'min_catch_time': np.min(self.catch_times),
            'max_catch_time': np.max(self.catch_times),
        }
    
    def get_training_stats(self) -> Dict[str, float]:
        """Get training statistics.
        
        Returns:
            Dictionary of training metrics
        """
        if not self.policy_losses:
            return {}
        
        return {
            'mean_policy_loss': np.mean(self.policy_losses),
            'mean_value_loss': np.mean(self.value_losses),
            'mean_entropy': np.mean(self.entropies),
        }
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.fps_history:
            return {'fps': 0.0, 'timesteps_per_sec': 0.0}
        
        return {
            'fps': np.mean(self.fps_history),
            'timesteps_per_sec': np.mean(self.timesteps_per_sec),
        }
    
    def get_emergent_behavior_stats(self) -> Dict[str, Any]:
        """Get emergent behavior statistics.
        
        Returns:
            Dictionary with emergent behavior metrics
        """
        total_interactions = sum(self.object_interactions.values())
        
        return {
            'total_object_interactions': total_interactions,
            'interaction_breakdown': dict(self.object_interactions),
            'coordination_events': self.coordination_events,
            'tool_use_rate': total_interactions / max(self.total_episodes, 1),
        }
    
    def get_all_stats(self) -> Dict[str, Any]:
        """Get all statistics combined.
        
        Returns:
            Dictionary with all metrics
        """
        stats = {
            'total_episodes': self.total_episodes,
            'total_timesteps': self.total_timesteps,
            'training_time': time.time() - self.start_time,
        }
        
        stats.update(self.get_episode_stats())
        stats.update(self.get_win_rates())
        stats.update(self.get_catch_stats())
        stats.update(self.get_training_stats())
        stats.update(self.get_performance_stats())
        stats.update(self.get_emergent_behavior_stats())
        
        return stats
    
    def print_summary(self):
        """Print summary of metrics."""
        stats = self.get_all_stats()
        
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Total Episodes: {stats.get('total_episodes', 0)}")
        print(f"Total Timesteps: {stats.get('total_timesteps', 0)}")
        print(f"Training Time: {stats.get('training_time', 0):.2f}s")
        print("\n" + "-"*60)
        print("EPISODE STATS")
        print("-"*60)
        print(f"Mean Reward: {stats.get('mean_reward', 0):.2f} ± {stats.get('std_reward', 0):.2f}")
        print(f"Mean Length: {stats.get('mean_length', 0):.1f} ± {stats.get('std_length', 0):.1f}")
        print(f"Hider Win Rate: {stats.get('hider_win_rate', 0):.2%}")
        print(f"Seeker Win Rate: {stats.get('seeker_win_rate', 0):.2%}")
        print("\n" + "-"*60)
        print("PERFORMANCE")
        print("-"*60)
        print(f"FPS: {stats.get('fps', 0):.1f}")
        print(f"Timesteps/sec: {stats.get('timesteps_per_sec', 0):.1f}")
        print("\n" + "-"*60)
        print("EMERGENT BEHAVIORS")
        print("-"*60)
        print(f"Total Object Interactions: {stats.get('total_object_interactions', 0)}")
        print(f"Tool Use Rate: {stats.get('tool_use_rate', 0):.2f}")
        print(f"Coordination Events: {stats.get('coordination_events', 0)}")
        print("="*60 + "\n")


def compute_explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Compute explained variance.
    
    Args:
        y_pred: Predicted values
        y_true: True values
        
    Returns:
        Explained variance ratio
    """
    var_y = np.var(y_true)
    if var_y == 0:
        return 0.0
    return 1.0 - np.var(y_true - y_pred) / var_y


def compute_gae(rewards: np.ndarray,
                values: np.ndarray,
                dones: np.ndarray,
                gamma: float = 0.99,
                gae_lambda: float = 0.95) -> np.ndarray:
    """Compute Generalized Advantage Estimation.
    
    Args:
        rewards: Array of rewards
        values: Array of value estimates
        dones: Array of done flags
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        
    Returns:
        Array of advantages
    """
    advantages = np.zeros_like(rewards)
    last_advantage = 0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]
        
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        advantages[t] = last_advantage = delta + gamma * gae_lambda * (1 - dones[t]) * last_advantage
    
    return advantages

