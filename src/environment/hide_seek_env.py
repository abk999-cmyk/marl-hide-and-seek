"""Gymnasium-compatible environment for hide and seek.

Provides OpenAI Gym interface for training RL agents in Webots hide-and-seek simulation.
"""

from typing import Dict, List, Tuple, Optional, Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml
import os
import subprocess
import time
import socket
import logging

from .observation_space import ObservationProcessor
from .reward_shaper import RewardShaper
from .webots_communication import create_webots_bridge, WebotsEnvironmentBridge


class HideSeekEnv(gym.Env):
    """Multi-agent hide-and-seek environment.
    
    Follows Gymnasium API for compatibility with Stable-Baselines3 and RLlib.
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 60}
    
    def __init__(self,
                 config_path: Optional[str] = None,
                 render_mode: Optional[str] = None,
                 world_file: Optional[str] = None,
                 team_size: int = 2,
                 **kwargs):
        """Initialize environment.
        
        Args:
            config_path: Path to environment configuration YAML
            render_mode: Rendering mode ('human', 'rgb_array', or None)
            world_file: Path to Webots world file
            team_size: Number of agents per team
            **kwargs: Additional configuration overrides
        """
        super().__init__()
        
        # Load configuration
        self.config = self._load_config(config_path)
        self.config.update(kwargs)  # Override with kwargs
        
        # Environment parameters
        self.team_size = team_size
        self.num_hiders = team_size
        self.num_seekers = team_size
        
        # Rendering
        self.render_mode = render_mode
        self.world_file = world_file or self._get_default_world_file()
        
        # Webots bridge
        self.webots_bridge: Optional[WebotsEnvironmentBridge] = None
        self.use_mock = kwargs.get('use_mock', True)  # Use mock by default for testing
        
        # Observation and reward processors
        self.obs_processor = ObservationProcessor(self.config.get('observations', {}))
        self.reward_shaper = RewardShaper(self.config.get('rewards', {}))
        
        # Define observation and action spaces
        self._setup_spaces()
        
        # Episode state
        self.current_step = 0
        self.episode_count = 0
        self.done = False
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from YAML file."""
        if config_path is None:
            # Default config path
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            config_path = os.path.join(project_root, 'config', 'environment.yaml')
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            print(f"Warning: Config file not found at {config_path}, using defaults")
            return {}
    
    def _get_default_world_file(self) -> str:
        """Get default Webots world file path."""
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(project_root, 'RL_Drones', 'worlds', 'hide_seek_main.wbt')
    
    def _setup_spaces(self):
        """Setup observation and action spaces."""
        # Get observation space for each team
        hider_obs_space = self.obs_processor.get_observation_space('hider')
        seeker_obs_space = self.obs_processor.get_observation_space('seeker')
        
        # Multi-agent observation space (dict of dicts)
        self.observation_space = spaces.Dict({
            'hiders': spaces.Tuple([hider_obs_space] * self.num_hiders),
            'seekers': spaces.Tuple([seeker_obs_space] * self.num_seekers),
        })
        
        # Action space: continuous velocity + discrete interaction
        single_action_space = spaces.Dict({
            'velocity': spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32
            ),
            'interaction': spaces.Discrete(4)  # 0: none, 1: grab, 2: release, 3: lock
        })
        
        self.action_space = spaces.Dict({
            'hiders': spaces.Tuple([single_action_space] * self.num_hiders),
            'seekers': spaces.Tuple([single_action_space] * self.num_seekers),
        })
    
    def reset(self, 
             seed: Optional[int] = None,
             options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        """Reset the environment.
        
        Args:
            seed: Random seed
            options: Additional options
            
        Returns:
            Tuple of (observations, info)
        """
        super().reset(seed=seed)
        
        # Reset episode state
        self.current_step = 0
        self.done = False
        self.episode_count += 1
        
        # Reset processors
        self.obs_processor.reset()
        self.reward_shaper.reset()
        
        # Connect to Webots
        if self.webots_bridge is None:
            self.webots_bridge = create_webots_bridge(
                use_mock=self.use_mock,
                team_size=self.team_size
            )
            if not self.webots_bridge.connect():
                logging.warning("Using mock Webots connection")
        
        # Reset simulation via bridge
        state = self.webots_bridge.reset_simulation(team_size=self.team_size)
        
        # Get initial observations
        observations = self._get_observations_from_state(state)
        info = self._get_info_from_state(state)
        
        return observations, info
    
    def step(self, actions: Dict) -> Tuple[Dict, Dict, bool, bool, Dict]:
        """Execute one environment step.
        
        Args:
            actions: Dictionary with 'hiders' and 'seekers' action lists
            
        Returns:
            Tuple of (observations, rewards, terminated, truncated, info)
        """
        self.current_step += 1
        
        # Step simulation with actions
        state = self.webots_bridge.step_simulation(actions)
        self.last_state = state  # Store for reward computation
        
        # Get new observations
        observations = self._get_observations_from_state(state)
        info = self._get_info_from_state(state)
        rewards = self._compute_rewards(observations, actions, info)
        terminated, truncated = self._check_done_from_state(state)
        
        return observations, rewards, terminated, truncated, info
    
    def render(self):
        """Render the environment.
        
        Webots handles rendering automatically if window is open.
        """
        if self.render_mode == 'human':
            # Webots GUI is already rendering
            pass
        elif self.render_mode == 'rgb_array':
            # Get frame from supervisor camera
            return self._get_frame()
        return None
    
    def close(self):
        """Close the environment and cleanup resources."""
        if self.webots_bridge:
            self.webots_bridge.disconnect()
    
    def _get_observations_from_state(self, state: Optional[Dict]) -> Dict:
        """Get observations from state.
        
        Args:
            state: State dictionary from Webots
            
        Returns:
            Processed observations dictionary
        """
        if state is None:
            # Fallback to empty observations
            return {'hiders': [], 'seekers': []}
        
        observations = {
            'hiders': [],
            'seekers': [],
        }
        
        # Process hider observations
        if 'hiders' in state:
            for i, raw_obs in enumerate(state['hiders']):
                processed = self.obs_processor.process_observation(raw_obs, i, 'hider')
                observations['hiders'].append(processed)
        
        # Process seeker observations
        if 'seekers' in state:
            for i, raw_obs in enumerate(state['seekers']):
                processed = self.obs_processor.process_observation(raw_obs, i, 'seeker')
                observations['seekers'].append(processed)
        
        return observations
    
    def _compute_rewards(self, observations: Dict, actions: Dict, info: Dict) -> Dict:
        """Compute rewards for all agents.
        
        Args:
            observations: Current observations
            actions: Actions taken
            info: Environment info dictionary
            
        Returns:
            Dictionary with rewards for each team
        """
        # Compute hider rewards
        hider_rewards = []
        for i in range(self.num_hiders):
            reward = self.reward_shaper.compute_hider_reward(
                i,
                observations['hiders'][i],
                actions['hiders'][i],
                info['hiders'][i]
            )
            hider_rewards.append(reward)
        
        # Compute seeker rewards
        seeker_rewards = []
        for i in range(self.num_seekers):
            reward = self.reward_shaper.compute_seeker_reward(
                i,
                observations['seekers'][i],
                actions['seekers'][i],
                info['seekers'][i]
            )
            seeker_rewards.append(reward)
        
        return {
            'hiders': hider_rewards,
            'seekers': seeker_rewards,
        }
    
    def _check_done_from_state(self, state: Optional[Dict]) -> Tuple[bool, bool]:
        """Check if episode is done.
        
        Args:
            state: Current state from Webots
            
        Returns:
            Tuple of (terminated, truncated)
        """
        if state is None:
            return False, False
        
        game_state = state.get('game_state', {})
        
        # Terminated: Natural episode end
        terminated = game_state.get('game_over', False)
        
        # Truncated: Max steps reached
        max_steps = self.config.get('game_rules', {}).get('episode_timeout', 300) * 60
        truncated = self.current_step >= max_steps
        
        return terminated, truncated
    
    def _get_info_from_state(self, state: Optional[Dict]) -> Dict:
        """Get additional info dictionary from state.
        
        Args:
            state: Current state from Webots
            
        Returns:
            Dictionary with per-agent info
        """
        if state is None:
            state = {}
        
        game_state = state.get('game_state', {})
        
        info = {
            'hiders': [],
            'seekers': [],
            'episode': self.episode_count,
            'step': self.current_step,
            'game_state': game_state,
        }
        
        # Extract hider info
        for i in range(self.num_hiders):
            hider_info = {
                'caught': False,
                'just_caught': False,
                'collision': False,
                'out_of_bounds': False,
                'moved_object': False,
                'locked_object': False,
                'phase': game_state.get('phase', 'prep'),
                'episode_done': game_state.get('game_over', False),
            }
            info['hiders'].append(hider_info)
        
        # Extract seeker info
        for i in range(self.num_seekers):
            seeker_info = {
                'just_caught_hider': False,
                'caught_all_hiders': False,
                'newly_spotted_hider': False,
                'collision': False,
                'out_of_bounds': False,
                'phase': game_state.get('phase', 'prep'),
            }
            info['seekers'].append(seeker_info)
        
        return info
    
    def _get_frame(self) -> Optional[np.ndarray]:
        """Get RGB frame for rendering.
        
        Returns:
            RGB image array or None
        """
        # Get frame from supervisor camera
        # Placeholder
        return np.zeros((480, 640, 3), dtype=np.uint8)


# Register environment
gym.register(
    id='HideSeek-v0',
    entry_point='src.environment.hide_seek_env:HideSeekEnv',
    max_episode_steps=18000,  # 5 minutes at 60 FPS
)

