"""Reward shaping for hide and seek environment.

Implements sophisticated reward functions for both hiders and seekers to
encourage emergent behaviors and efficient learning.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import math


class RewardShaper:
    """Reward shaping for hide and seek agents."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize reward shaper with configuration.
        
        Args:
            config: Configuration dictionary with reward parameters
        """
        self.config = config or {}
        
        # Hider rewards (from config or defaults)
        self.hider_rewards = self.config.get('hider', {
            'survive_full_episode': 10.0,
            'per_timestep_hidden': 0.01,
            'use_object_as_cover': 5.0,
            'caught_penalty': -10.0,
            'movement_penalty': -0.001,
            'collision_penalty': -1.0,
            'distance_from_seeker_bonus': 0.005,
            'behind_cover_bonus': 0.02,
            'move_object': 1.0,
            'lock_object': 2.0,
            'out_of_bounds': -5.0,
            'idle_penalty': -0.001,
        })
        
        # Seeker rewards
        self.seeker_rewards = self.config.get('seeker', {
            'catch_hider': 10.0,
            'catch_all_hiders': 50.0,
            'approach_hider_bonus': 0.01,
            'spot_hider_bonus': 2.0,
            'collision_penalty': -1.0,
            'out_of_bounds': -5.0,
            'idle_penalty': -0.001,
            'time_penalty': -0.01,
        })
        
        # Shared parameters
        self.curiosity_scale = self.config.get('shared', {}).get('curiosity_bonus_scale', 0.001)
        
        # Track previous states for delta-based rewards
        self.prev_hider_distances: Dict[int, float] = {}
        self.prev_seeker_distances: Dict[int, float] = {}
        self.prev_hider_positions: Dict[int, np.ndarray] = {}
        self.prev_seeker_positions: Dict[int, np.ndarray] = {}
        
    def compute_hider_reward(self, 
                            agent_id: int,
                            observation: Dict,
                            action: Dict,
                            info: Dict) -> float:
        """Compute reward for a hider agent.
        
        Args:
            agent_id: Hider agent ID
            observation: Current observation dictionary
            action: Action taken
            info: Additional info (caught status, collisions, etc.)
            
        Returns:
            Total reward for this timestep
        """
        reward = 0.0
        
        # Survival reward (per timestep not caught)
        if not info.get('caught', False):
            reward += self.hider_rewards['per_timestep_hidden']
        
        # Penalty for being caught
        if info.get('just_caught', False):
            reward += self.hider_rewards['caught_penalty']
        
        # Bonus for surviving full episode
        if info.get('episode_done', False) and not info.get('caught', False):
            reward += self.hider_rewards['survive_full_episode']
        
        # Distance from nearest seeker bonus
        visible_seekers = observation.get('visible_seekers', [])
        if visible_seekers:
            min_seeker_dist = min(s['distance'] for s in visible_seekers)
            
            # Track distance change
            if agent_id in self.prev_hider_distances:
                dist_change = min_seeker_dist - self.prev_hider_distances[agent_id]
                if dist_change > 0:  # Increased distance from seeker
                    reward += self.hider_rewards['distance_from_seeker_bonus'] * dist_change
            
            self.prev_hider_distances[agent_id] = min_seeker_dist
        
        # Behind cover bonus
        if self._is_behind_cover(observation):
            reward += self.hider_rewards['behind_cover_bonus']
        
        # Object interaction rewards
        if info.get('moved_object', False):
            reward += self.hider_rewards['move_object']
        
        if info.get('locked_object', False):
            reward += self.hider_rewards['lock_object']
        
        # Movement penalty (encourage efficiency)
        velocity = action.get('velocity', [0, 0, 0])
        movement_magnitude = math.sqrt(sum(v**2 for v in velocity))
        reward += self.hider_rewards['movement_penalty'] * movement_magnitude
        
        # Collision penalty
        if info.get('collision', False):
            reward += self.hider_rewards['collision_penalty']
        
        # Out of bounds penalty
        if info.get('out_of_bounds', False):
            reward += self.hider_rewards['out_of_bounds']
        
        # Idle penalty (encourage exploration in prep phase)
        if info.get('phase') == 'prep' and movement_magnitude < 0.1:
            reward += self.hider_rewards['idle_penalty']
        
        # Curiosity bonus (intrinsic motivation)
        if 'curiosity_reward' in info:
            reward += self.curiosity_scale * info['curiosity_reward']
        
        return reward
    
    def compute_seeker_reward(self,
                             agent_id: int,
                             observation: Dict,
                             action: Dict,
                             info: Dict) -> float:
        """Compute reward for a seeker agent.
        
        Args:
            agent_id: Seeker agent ID
            observation: Current observation dictionary
            action: Action taken
            info: Additional info
            
        Returns:
            Total reward for this timestep
        """
        reward = 0.0
        
        # Only give rewards during seek phase
        if info.get('phase') != 'seek':
            return 0.0
        
        # Catch rewards
        if info.get('just_caught_hider', False):
            reward += self.seeker_rewards['catch_hider']
        
        if info.get('caught_all_hiders', False):
            reward += self.seeker_rewards['catch_all_hiders']
        
        # Approach hider bonus (reward for reducing distance)
        visible_hiders = observation.get('visible_hiders', [])
        if visible_hiders:
            # Only consider uncaught hiders
            uncaught_hiders = [h for h in visible_hiders if not h.get('caught', False)]
            
            if uncaught_hiders:
                min_hider_dist = min(h['distance'] for h in uncaught_hiders)
                
                # Track distance change
                if agent_id in self.prev_seeker_distances:
                    dist_change = self.prev_seeker_distances[agent_id] - min_hider_dist
                    if dist_change > 0:  # Decreased distance to hider
                        reward += self.seeker_rewards['approach_hider_bonus'] * dist_change
                
                self.prev_seeker_distances[agent_id] = min_hider_dist
                
                # Spot hider bonus (first time seeing a hider)
                if info.get('newly_spotted_hider', False):
                    reward += self.seeker_rewards['spot_hider_bonus']
        
        # Time penalty (encourage efficiency)
        reward += self.seeker_rewards['time_penalty']
        
        # Collision penalty
        if info.get('collision', False):
            reward += self.seeker_rewards['collision_penalty']
        
        # Out of bounds penalty
        if info.get('out_of_bounds', False):
            reward += self.seeker_rewards['out_of_bounds']
        
        # Idle penalty
        velocity = action.get('velocity', [0, 0, 0])
        movement_magnitude = math.sqrt(sum(v**2 for v in velocity))
        if movement_magnitude < 0.1:
            reward += self.seeker_rewards['idle_penalty']
        
        # Curiosity bonus
        if 'curiosity_reward' in info:
            reward += self.curiosity_scale * info['curiosity_reward']
        
        return reward
    
    def compute_team_reward(self,
                           team: str,
                           observations: List[Dict],
                           actions: List[Dict],
                           infos: List[Dict]) -> List[float]:
        """Compute rewards for an entire team.
        
        Args:
            team: Team name ('hider' or 'seeker')
            observations: List of observations for each agent
            actions: List of actions for each agent
            infos: List of info dicts for each agent
            
        Returns:
            List of rewards for each agent
        """
        rewards = []
        
        for i, (obs, action, info) in enumerate(zip(observations, actions, infos)):
            if team == 'hider':
                reward = self.compute_hider_reward(i, obs, action, info)
            else:
                reward = self.compute_seeker_reward(i, obs, action, info)
            
            rewards.append(reward)
        
        return rewards
    
    def _is_behind_cover(self, observation: Dict) -> bool:
        """Check if agent is behind cover (has objects between them and seekers).
        
        Args:
            observation: Agent observation
            
        Returns:
            True if behind cover, False otherwise
        """
        # Simplified cover detection
        # In full implementation, would use ray-casting or more sophisticated geometry
        visible_seekers = observation.get('visible_seekers', [])
        visible_objects = observation.get('visible_objects', [])
        
        if not visible_seekers or not visible_objects:
            return False
        
        # Heuristic: If there are objects closer than the nearest seeker, likely behind cover
        min_seeker_dist = min(s['distance'] for s in visible_seekers)
        min_object_dist = min(o['distance'] for o in visible_objects)
        
        return min_object_dist < min_seeker_dist * 0.8
    
    def reset(self):
        """Reset tracking for new episode."""
        self.prev_hider_distances.clear()
        self.prev_seeker_distances.clear()
        self.prev_hider_positions.clear()
        self.prev_seeker_positions.clear()


class CuriosityReward:
    """Intrinsic motivation via curiosity-driven exploration.
    
    Implements Random Network Distillation (RND) for curiosity rewards.
    """
    
    def __init__(self, observation_dim: int, hidden_dim: int = 128):
        """Initialize curiosity module.
        
        Args:
            observation_dim: Dimension of observation space
            hidden_dim: Hidden layer dimension
        """
        self.observation_dim = observation_dim
        self.hidden_dim = hidden_dim
        
        # In full implementation, would use neural networks
        # Placeholder for now
        self.visit_counts = {}
    
    def compute_curiosity(self, observation: np.ndarray) -> float:
        """Compute curiosity reward for observation.
        
        Args:
            observation: Current observation
            
        Returns:
            Curiosity reward (higher for novel states)
        """
        # Simplified curiosity: reward based on state novelty
        # In full implementation: RND with target and predictor networks
        
        # Hash observation to discrete state
        obs_hash = tuple(np.round(observation, 1).tolist())
        
        # Count visits
        if obs_hash not in self.visit_counts:
            self.visit_counts[obs_hash] = 0
        
        self.visit_counts[obs_hash] += 1
        
        # Reward inversely proportional to visit count
        curiosity = 1.0 / math.sqrt(self.visit_counts[obs_hash])
        
        return curiosity
    
    def reset(self):
        """Reset visit counts for new episode."""
        # Keep visit counts across episodes for better exploration
        pass


def compute_shaped_reward(base_reward: float,
                         potential_prev: float,
                         potential_curr: float,
                         gamma: float = 0.99) -> float:
    """Apply potential-based reward shaping.
    
    Args:
        base_reward: Original reward
        potential_prev: Previous state potential
        potential_curr: Current state potential
        gamma: Discount factor
        
    Returns:
        Shaped reward
    """
    shaping = gamma * potential_curr - potential_prev
    return base_reward + shaping

