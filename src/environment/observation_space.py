"""Observation space processing for hide and seek environment.

Handles:
- Observation space definition
- Sensor fusion from multiple modalities
- Normalization and scaling
- Frame stacking for temporal context
- Visibility masking based on perception range
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import gymnasium as gym
from collections import deque


class ObservationProcessor:
    """Process raw observations into normalized RL-ready format."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize observation processor.
        
        Args:
            config: Configuration dictionary with observation parameters
        """
        self.config = config or {}
        
        # Observation type
        self.obs_type = self.config.get('type', 'simplified')  # simplified, vision, hybrid
        
        # Perception range
        self.perception_range = self.config.get('perception_range', 6.0)
        
        # Normalization parameters
        self.arena_half_size = np.array([12.0, 7.5, 4.0])  # Half of arena dimensions
        self.max_velocity = 1.5
        self.max_distance = self.perception_range
        
        # Frame stacking - DISABLED by default for stability
        self.frame_stack = self.config.get('frame_stack', 1)  # Changed from 4 to 1
        self.frame_buffer: Dict[int, deque] = {}
        
        # Agent counts
        self.max_visible_agents = 10
        self.max_visible_objects = 10
        
        # Distance sensors
        self.num_distance_sensors = 8
        
    def get_observation_space(self, team: str) -> gym.spaces.Space:
        """Get Gymnasium observation space for a team.
        
        Args:
            team: Team name ('hider' or 'seeker')
            
        Returns:
            Gymnasium Space object
        """
        if self.obs_type == 'simplified':
            return self._get_simplified_space(team)
        elif self.obs_type == 'vision':
            return self._get_vision_space(team)
        else:
            return self._get_hybrid_space(team)
    
    def _get_simplified_space(self, team: str) -> gym.spaces.Dict:
        """Get simplified observation space (OpenAI style).
        
        Includes:
        - Self state (position, velocity)
        - Relative positions of visible agents
        - Relative positions of visible objects
        - Distance sensor readings
        - Phase indicator
        - Time remaining
        """
        space_dict = {
            # Self state (normalized)
            'self_position': gym.spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32
            ),
            'self_velocity': gym.spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32
            ),
            
            # Distance sensors (normalized to [0, 1])
            'distance_sensors': gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.num_distance_sensors,), dtype=np.float32
            ),
            
            # Visible agents (relative positions, normalized)
            'visible_agents': gym.spaces.Box(
                low=-1.0, high=1.0, 
                shape=(self.max_visible_agents, 3),  # (N, [dx, dy, dz])
                dtype=np.float32
            ),
            'visible_agents_mask': gym.spaces.Box(
                low=0, high=1,
                shape=(self.max_visible_agents,),
                dtype=np.int8
            ),
            
            # Visible objects
            'visible_objects': gym.spaces.Box(
                low=-1.0, high=1.0,
                shape=(self.max_visible_objects, 4),  # (M, [dx, dy, dz, locked])
                dtype=np.float32
            ),
            'visible_objects_mask': gym.spaces.Box(
                low=0, high=1,
                shape=(self.max_visible_objects,),
                dtype=np.int8
            ),
            
            # Game state
            'phase': gym.spaces.Box(
                low=0, high=1, shape=(2,), dtype=np.float32  # One-hot: [prep, seek]
            ),
            'time_remaining': gym.spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            ),
        }
        
        # Team-specific observations
        if team == 'hider':
            space_dict['caught'] = gym.spaces.Box(
                low=0, high=1, shape=(1,), dtype=np.float32
            )
        else:  # seeker
            space_dict['num_caught'] = gym.spaces.Box(
                low=0, high=1, shape=(1,), dtype=np.float32  # Normalized by team size
            )
        
        return gym.spaces.Dict(space_dict)
    
    def _get_vision_space(self, team: str) -> gym.spaces.Dict:
        """Get vision-based observation space with camera."""
        # Camera observations
        space_dict = {
            'camera_image': gym.spaces.Box(
                low=0, high=255,
                shape=(64, 64, 3),  # RGB image
                dtype=np.uint8
            ),
            
            # Proprioceptive
            'self_position': gym.spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32
            ),
            'self_velocity': gym.spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32
            ),
            
            # Distance sensors
            'distance_sensors': gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.num_distance_sensors,), dtype=np.float32
            ),
            
            # Game state
            'phase': gym.spaces.Box(
                low=0, high=1, shape=(2,), dtype=np.float32
            ),
            'time_remaining': gym.spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            ),
        }
        
        return gym.spaces.Dict(space_dict)
    
    def _get_hybrid_space(self, team: str) -> gym.spaces.Dict:
        """Get hybrid observation space (vision + simplified)."""
        # Combination of both
        simple_space = self._get_simplified_space(team).spaces
        vision_space = self._get_vision_space(team).spaces
        
        # Merge dictionaries
        hybrid_dict = {**simple_space, **vision_space}
        
        return gym.spaces.Dict(hybrid_dict)
    
    def process_observation(self, 
                          raw_obs: Dict,
                          agent_id: int,
                          team: str) -> Dict[str, np.ndarray]:
        """Process raw observation into normalized format.
        
        Args:
            raw_obs: Raw observation from supervisor
            agent_id: Agent ID for frame stacking
            team: Team name
            
        Returns:
            Processed observation dictionary
        """
        if self.obs_type == 'simplified':
            processed = self._process_simplified(raw_obs, team)
        elif self.obs_type == 'vision':
            processed = self._process_vision(raw_obs, team)
        else:
            processed = self._process_hybrid(raw_obs, team)
        
        # Apply frame stacking
        if self.frame_stack > 1:
            processed = self._apply_frame_stacking(processed, agent_id)
        
        return processed
    
    def _process_simplified(self, raw_obs: Dict, team: str) -> Dict[str, np.ndarray]:
        """Process simplified observations."""
        processed = {}
        
        # Self state
        position = np.array(raw_obs.get('position', [0, 0, 0]), dtype=np.float32)
        velocity = np.array(raw_obs.get('velocity', [0, 0, 0]), dtype=np.float32)
        
        # Normalize
        processed['self_position'] = self._normalize_position(position)
        processed['self_velocity'] = self._normalize_velocity(velocity)
        
        # Distance sensors (if available)
        distance_readings = raw_obs.get('distance_sensors', [self.perception_range] * self.num_distance_sensors)
        processed['distance_sensors'] = np.array([
            min(d, self.perception_range) / self.perception_range 
            for d in distance_readings
        ], dtype=np.float32)
        
        # Visible agents
        visible_agents = raw_obs.get('visible_agents', [])
        agents_array, agents_mask = self._process_visible_entities(
            visible_agents, self.max_visible_agents, include_locked=False
        )
        processed['visible_agents'] = agents_array
        processed['visible_agents_mask'] = agents_mask
        
        # Visible objects
        visible_objects = raw_obs.get('visible_objects', [])
        objects_array, objects_mask = self._process_visible_entities(
            visible_objects, self.max_visible_objects, include_locked=True
        )
        processed['visible_objects'] = objects_array
        processed['visible_objects_mask'] = objects_mask
        
        # Game state
        phase = raw_obs.get('phase', 'prep')
        processed['phase'] = np.array([
            1.0 if phase == 'prep' else 0.0,
            1.0 if phase == 'seek' else 0.0
        ], dtype=np.float32)
        
        time_remaining = raw_obs.get('time_remaining', 0)
        max_time = 240 if phase == 'seek' else 45
        processed['time_remaining'] = np.array([
            time_remaining / max_time
        ], dtype=np.float32)
        
        # Team-specific
        if team == 'hider':
            processed['caught'] = np.array([
                1.0 if raw_obs.get('caught', False) else 0.0
            ], dtype=np.float32)
        else:
            num_caught = raw_obs.get('num_caught', 0)
            team_size = raw_obs.get('team_size', 2)
            processed['num_caught'] = np.array([
                num_caught / team_size
            ], dtype=np.float32)
        
        return processed
    
    def _process_vision(self, raw_obs: Dict, team: str) -> Dict[str, np.ndarray]:
        """Process vision-based observations."""
        processed = {}
        
        # Camera image
        camera_img = raw_obs.get('camera_image')
        if camera_img is not None:
            processed['camera_image'] = np.array(camera_img, dtype=np.uint8)
        else:
            # Placeholder if no image
            processed['camera_image'] = np.zeros((64, 64, 3), dtype=np.uint8)
        
        # Proprioceptive (same as simplified)
        position = np.array(raw_obs.get('position', [0, 0, 0]), dtype=np.float32)
        velocity = np.array(raw_obs.get('velocity', [0, 0, 0]), dtype=np.float32)
        
        processed['self_position'] = self._normalize_position(position)
        processed['self_velocity'] = self._normalize_velocity(velocity)
        
        # Distance sensors
        distance_readings = raw_obs.get('distance_sensors', [self.perception_range] * self.num_distance_sensors)
        processed['distance_sensors'] = np.array([
            min(d, self.perception_range) / self.perception_range 
            for d in distance_readings
        ], dtype=np.float32)
        
        # Game state
        phase = raw_obs.get('phase', 'prep')
        processed['phase'] = np.array([
            1.0 if phase == 'prep' else 0.0,
            1.0 if phase == 'seek' else 0.0
        ], dtype=np.float32)
        
        time_remaining = raw_obs.get('time_remaining', 0)
        max_time = 240 if phase == 'seek' else 45
        processed['time_remaining'] = np.array([time_remaining / max_time], dtype=np.float32)
        
        return processed
    
    def _process_hybrid(self, raw_obs: Dict, team: str) -> Dict[str, np.ndarray]:
        """Process hybrid observations."""
        # Combine simplified and vision processing
        processed = self._process_simplified(raw_obs, team)
        vision_obs = self._process_vision(raw_obs, team)
        
        # Add camera image
        processed['camera_image'] = vision_obs['camera_image']
        
        return processed
    
    def _process_visible_entities(self,
                                  entities: List[Dict],
                                  max_count: int,
                                  include_locked: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Process list of visible entities (agents or objects).
        
        Args:
            entities: List of entity dictionaries
            max_count: Maximum number to include
            include_locked: Whether to include locked state
            
        Returns:
            Tuple of (entity_array, mask)
        """
        feature_dim = 4 if include_locked else 3
        entity_array = np.zeros((max_count, feature_dim), dtype=np.float32)
        mask = np.zeros(max_count, dtype=np.int8)
        
        for i, entity in enumerate(entities[:max_count]):
            # Relative position
            rel_pos = entity.get('relative_position', [0, 0, 0])
            normalized_pos = self._normalize_relative_position(rel_pos)
            
            entity_array[i, :3] = normalized_pos
            
            if include_locked:
                entity_array[i, 3] = 1.0 if entity.get('locked', False) else 0.0
            
            mask[i] = 1
        
        return entity_array, mask
    
    def _normalize_position(self, position: np.ndarray) -> np.ndarray:
        """Normalize position to [-1, 1]."""
        return position / self.arena_half_size
    
    def _normalize_velocity(self, velocity: np.ndarray) -> np.ndarray:
        """Normalize velocity to [-1, 1]."""
        return velocity / self.max_velocity
    
    def _normalize_relative_position(self, rel_pos: List[float]) -> np.ndarray:
        """Normalize relative position based on perception range."""
        rel_pos_array = np.array(rel_pos, dtype=np.float32)
        return rel_pos_array / self.max_distance
    
    def _apply_frame_stacking(self, observation: Dict[str, np.ndarray], agent_id: int) -> Dict[str, np.ndarray]:
        """Apply frame stacking for temporal context.
        
        Args:
            observation: Current observation
            agent_id: Agent ID
            
        Returns:
            Stacked observation
        """
        # Initialize buffer if needed
        if agent_id not in self.frame_buffer:
            self.frame_buffer[agent_id] = deque(maxlen=self.frame_stack)
            # Fill with current observation
            for _ in range(self.frame_stack):
                self.frame_buffer[agent_id].append(observation.copy())
        else:
            self.frame_buffer[agent_id].append(observation.copy())
        
        # Stack frames along new axis
        stacked = {}
        for key in observation.keys():
            # Get frames, using current observation as fallback if key doesn't exist
            frames = []
            for frame in self.frame_buffer[agent_id]:
                if key in frame:
                    frames.append(frame[key])
                else:
                    # Use current observation value as fallback
                    frames.append(observation[key])
            stacked[key] = np.stack(frames, axis=0)  # Shape: (frame_stack, ...)
        
        return stacked
    
    def reset(self, agent_id: Optional[int] = None):
        """Reset frame buffers.
        
        Args:
            agent_id: Specific agent to reset, or None for all
        """
        if agent_id is not None:
            if agent_id in self.frame_buffer:
                del self.frame_buffer[agent_id]
        else:
            self.frame_buffer.clear()

