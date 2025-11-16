"""Multi-agent coordination for hide and seek.

Implements:
- CTDE (Centralized Training, Decentralized Execution)
- Self-play mechanism with policy pools
- Parameter sharing within teams
- Opponent modeling (optional)
"""

from typing import Dict, List, Optional, Tuple
import logging
import copy
import numpy as np
import torch

from src.agents.ppo_agent import PPOAgent


class PolicyPool:
    """Pool of opponent policies for self-play."""
    
    def __init__(self, max_size: int = 10, sampling_strategy: str = 'recent'):
        """Initialize policy pool.
        
        Args:
            max_size: Maximum number of policies to keep
            sampling_strategy: Strategy for sampling policies ('recent', 'uniform', 'prioritized')
        """
        self.max_size = max_size
        self.sampling_strategy = sampling_strategy
        self.policies: List[Dict] = []
        self.win_rates: List[float] = []
        
    def add_policy(self, agent: PPOAgent, win_rate: float = 0.5, metadata: Optional[Dict] = None):
        """Add policy to pool.
        
        Args:
            agent: Agent to add
            win_rate: Win rate of this policy
            metadata: Optional metadata about the policy
        """
        # Deep copy the agent's state dict
        policy_state = {
            'state_dict': copy.deepcopy(agent.actor_critic.state_dict()),
            'win_rate': win_rate,
            'metadata': metadata or {},
        }
        
        self.policies.append(policy_state)
        self.win_rates.append(win_rate)
        
        # Remove oldest if exceeding max size
        if len(self.policies) > self.max_size:
            self.policies.pop(0)
            self.win_rates.pop(0)
        
        logging.info(f"Added policy to pool (size: {len(self.policies)}/{self.max_size}, win_rate: {win_rate:.3f})")
    
    def sample_policy(self) -> Optional[Dict]:
        """Sample a policy from the pool.
        
        Returns:
            Policy state dict or None if pool is empty
        """
        if not self.policies:
            return None
        
        if self.sampling_strategy == 'recent':
            # Sample from recent policies with higher probability
            weights = np.exp(np.linspace(0, 1, len(self.policies)))
            weights /= weights.sum()
            idx = np.random.choice(len(self.policies), p=weights)
        elif self.sampling_strategy == 'uniform':
            # Uniform sampling
            idx = np.random.randint(len(self.policies))
        elif self.sampling_strategy == 'prioritized':
            # Sample based on win rates (prefer stronger opponents)
            weights = np.array(self.win_rates)
            weights = weights / weights.sum()
            idx = np.random.choice(len(self.policies), p=weights)
        else:
            idx = 0
        
        return self.policies[idx]
    
    def get_latest_policy(self) -> Optional[Dict]:
        """Get the most recent policy.
        
        Returns:
            Latest policy state dict or None if pool is empty
        """
        return self.policies[-1] if self.policies else None
    
    def clear(self):
        """Clear the policy pool."""
        self.policies.clear()
        self.win_rates.clear()


class MultiAgentCoordinator:
    """Coordinate multi-agent training with CTDE and self-play."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize multi-agent coordinator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Multi-agent settings
        self.enabled = self.config.get('enabled', True)
        self.coordination_type = self.config.get('coordination_type', 'ctde')
        self.separate_policies = self.config.get('separate_policies', True)
        self.share_within_team = self.config.get('share_within_team', True)
        
        # Self-play settings
        self_play_config = self.config.get('self_play', {})
        self.self_play_enabled = self_play_config.get('enabled', True)
        self.policy_pool_size = self_play_config.get('policy_pool_size', 10)
        self.update_frequency = self_play_config.get('update_frequency', 1000000)
        self.sampling_strategy = self_play_config.get('sampling_strategy', 'recent')
        
        # Policy pools (one for each team)
        self.hider_policy_pool = PolicyPool(self.policy_pool_size, self.sampling_strategy)
        self.seeker_policy_pool = PolicyPool(self.policy_pool_size, self.sampling_strategy)
        
        # Agents (separate for each team if separate_policies=True)
        self.hider_agent: Optional[PPOAgent] = None
        self.seeker_agent: Optional[PPOAgent] = None
        
        # Training statistics
        self.timesteps_since_update = 0
        self.hider_wins = 0
        self.seeker_wins = 0
        self.total_games = 0
        
        logging.info("Multi-agent coordinator initialized")
        logging.info(f"Coordination type: {self.coordination_type}")
        logging.info(f"Self-play enabled: {self.self_play_enabled}")
    
    def setup_agents(self, 
                    observation_space,
                    action_space,
                    agent_config: Dict) -> Tuple[PPOAgent, Optional[PPOAgent]]:
        """Setup agents for training.
        
        Args:
            observation_space: Environment observation space
            action_space: Environment action space
            agent_config: Agent configuration
            
        Returns:
            Tuple of (hider_agent, seeker_agent). If not using separate policies,
            seeker_agent will be None.
        """
        # Create hider agent
        self.hider_agent = PPOAgent(
            observation_space,
            action_space,
            config=agent_config,
            device=agent_config.get('device', 'auto')
        )
        
        # Create seeker agent if using separate policies
        if self.separate_policies:
            self.seeker_agent = PPOAgent(
                observation_space,
                action_space,
                config=agent_config,
                device=agent_config.get('device', 'auto')
            )
        else:
            # Share same agent
            self.seeker_agent = self.hider_agent
        
        logging.info("Agents setup complete")
        return self.hider_agent, self.seeker_agent
    
    def update_policy_pools(self, timestep: int):
        """Update policy pools for self-play.
        
        Args:
            timestep: Current training timestep
        """
        if not self.self_play_enabled:
            return
        
        self.timesteps_since_update += 1
        
        # Check if it's time to update
        if self.timesteps_since_update >= self.update_frequency:
            # Compute win rates
            if self.total_games > 0:
                hider_win_rate = self.hider_wins / self.total_games
                seeker_win_rate = self.seeker_wins / self.total_games
            else:
                hider_win_rate = seeker_win_rate = 0.5
            
            # Add current policies to pools
            if self.hider_agent is not None:
                self.hider_policy_pool.add_policy(
                    self.hider_agent,
                    win_rate=hider_win_rate,
                    metadata={'timestep': timestep}
                )
            
            if self.seeker_agent is not None and self.separate_policies:
                self.seeker_policy_pool.add_policy(
                    self.seeker_agent,
                    win_rate=seeker_win_rate,
                    metadata={'timestep': timestep}
                )
            
            # Reset counters
            self.timesteps_since_update = 0
            self.hider_wins = 0
            self.seeker_wins = 0
            self.total_games = 0
            
            logging.info(f"Policy pools updated at timestep {timestep}")
            logging.info(f"Hider win rate: {hider_win_rate:.3f}, Seeker win rate: {seeker_win_rate:.3f}")
    
    def record_game_outcome(self, hider_won: bool):
        """Record game outcome for win rate tracking.
        
        Args:
            hider_won: Whether hiders won this game
        """
        if hider_won:
            self.hider_wins += 1
        else:
            self.seeker_wins += 1
        self.total_games += 1
    
    def load_opponent_policy(self, agent: PPOAgent, team: str) -> bool:
        """Load opponent policy from pool for training.
        
        Args:
            agent: Agent to load policy into
            team: Team name ('hider' or 'seeker')
            
        Returns:
            True if policy was loaded, False otherwise
        """
        if not self.self_play_enabled:
            return False
        
        # Select appropriate pool
        if team == 'hider':
            pool = self.hider_policy_pool
        else:
            pool = self.seeker_policy_pool
        
        # Sample policy from pool
        policy_state = pool.sample_policy()
        
        if policy_state is not None:
            # Load state dict into agent
            agent.actor_critic.load_state_dict(policy_state['state_dict'])
            logging.debug(f"Loaded opponent policy for {team} (win_rate: {policy_state['win_rate']:.3f})")
            return True
        
        return False
    
    def get_training_stats(self) -> Dict:
        """Get multi-agent training statistics.
        
        Returns:
            Dictionary of statistics
        """
        if self.total_games > 0:
            hider_win_rate = self.hider_wins / self.total_games
            seeker_win_rate = self.seeker_wins / self.total_games
        else:
            hider_win_rate = seeker_win_rate = 0.0
        
        return {
            'hider_pool_size': len(self.hider_policy_pool.policies),
            'seeker_pool_size': len(self.seeker_policy_pool.policies),
            'hider_win_rate': hider_win_rate,
            'seeker_win_rate': seeker_win_rate,
            'total_games': self.total_games,
            'timesteps_since_update': self.timesteps_since_update,
        }


class CTDECoordinator:
    """Centralized Training, Decentralized Execution coordinator."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize CTDE coordinator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Communication settings
        self.communication_enabled = self.config.get('communication', {}).get('enabled', False)
        self.message_size = self.config.get('communication', {}).get('message_size', 8)
        
        logging.info("CTDE coordinator initialized")
    
    def aggregate_team_observations(self, 
                                   team_observations: List[Dict],
                                   team: str) -> Dict:
        """Aggregate observations across team for centralized training.
        
        Args:
            team_observations: List of observations for team members
            team: Team name
            
        Returns:
            Aggregated observation
        """
        # Simple aggregation: concatenate all observations
        # In more sophisticated implementation, would use attention or graph networks
        
        aggregated = {
            'team': team,
            'num_agents': len(team_observations),
            'agent_observations': team_observations,
        }
        
        return aggregated
    
    def share_parameters_within_team(self, agents: List[PPOAgent]):
        """Share parameters across agents in the same team.
        
        Args:
            agents: List of agents in the team
        """
        if len(agents) <= 1:
            return
        
        # Use first agent's parameters as the reference
        reference_state = agents[0].actor_critic.state_dict()
        
        # Copy to all other agents
        for agent in agents[1:]:
            agent.actor_critic.load_state_dict(reference_state)
        
        logging.debug(f"Shared parameters across {len(agents)} agents")
    
    def compute_team_reward(self, 
                          individual_rewards: List[float],
                          team: str,
                          reward_sharing: float = 0.5) -> List[float]:
        """Compute team rewards with sharing.
        
        Args:
            individual_rewards: Individual rewards for each agent
            team: Team name
            reward_sharing: Fraction of team reward to share (0=individual, 1=fully shared)
            
        Returns:
            List of adjusted rewards
        """
        team_reward = sum(individual_rewards) / len(individual_rewards)
        
        # Mix individual and team rewards
        adjusted_rewards = [
            (1 - reward_sharing) * ind_reward + reward_sharing * team_reward
            for ind_reward in individual_rewards
        ]
        
        return adjusted_rewards


def create_multi_agent_coordinator(config: Dict) -> MultiAgentCoordinator:
    """Factory function to create multi-agent coordinator.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MultiAgentCoordinator instance
    """
    return MultiAgentCoordinator(config)

