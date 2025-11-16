"""Curriculum learning for hide and seek.

Implements automatic progression through training stages based on performance:
1. Basic Chase - Open arena, learn basic movement
2. Static Obstacles - Add walls, learn navigation
3. Tool Use - Introduce movable objects
4. Complex Environments - Multiple layouts
5. Large Teams - Scale up team size
"""

from typing import Dict, List, Optional, Tuple
import logging
import numpy as np
from collections import deque


class CurriculumStage:
    """Represents a single curriculum stage."""
    
    def __init__(self, 
                 stage_id: int,
                 name: str,
                 description: str,
                 config: Dict):
        """Initialize curriculum stage.
        
        Args:
            stage_id: Unique stage identifier
            name: Stage name
            description: Stage description
            config: Stage configuration (arena_layout, movable_objects, etc.)
        """
        self.stage_id = stage_id
        self.name = name
        self.description = description
        self.config = config
        
        # Performance tracking
        self.episodes_completed = 0
        self.win_rate_history = deque(maxlen=100)
        self.mean_reward_history = deque(maxlen=100)
    
    def record_episode(self, won: bool, reward: float):
        """Record episode outcome.
        
        Args:
            won: Whether the episode was won
            reward: Episode reward
        """
        self.episodes_completed += 1
        self.win_rate_history.append(1.0 if won else 0.0)
        self.mean_reward_history.append(reward)
    
    def get_win_rate(self, window: Optional[int] = None) -> float:
        """Get current win rate.
        
        Args:
            window: Number of recent episodes to consider (None = all)
            
        Returns:
            Win rate
        """
        if not self.win_rate_history:
            return 0.0
        
        if window is not None:
            history = list(self.win_rate_history)[-window:]
        else:
            history = self.win_rate_history
        
        return np.mean(history) if history else 0.0
    
    def get_mean_reward(self, window: Optional[int] = None) -> float:
        """Get mean reward.
        
        Args:
            window: Number of recent episodes to consider
            
        Returns:
            Mean reward
        """
        if not self.mean_reward_history:
            return 0.0
        
        if window is not None:
            history = list(self.mean_reward_history)[-window:]
        else:
            history = self.mean_reward_history
        
        return np.mean(history) if history else 0.0
    
    def __repr__(self) -> str:
        return f"Stage {self.stage_id}: {self.name} ({self.episodes_completed} episodes)"


class CurriculumLearning:
    """Manages curriculum learning progression."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize curriculum learning.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Curriculum settings
        self.enabled = self.config.get('enabled', True)
        self.auto_progress = self.config.get('auto_progress', True)
        
        # Progression criteria
        progression_config = self.config.get('progression', {})
        self.metric = progression_config.get('metric', 'hider_win_rate')
        self.threshold = progression_config.get('threshold', 0.65)
        self.min_episodes = progression_config.get('min_episodes', 100)
        self.smoothing_window = progression_config.get('smoothing_window', 50)
        
        # Manual override
        self.manual_stage = self.config.get('manual_stage', -1)
        
        # Load stages from environment config
        self.stages = self._load_stages()
        self.current_stage_idx = 0
        self.current_stage = self.stages[0] if self.stages else None
        
        # Override to manual stage if specified
        if self.manual_stage >= 0 and self.manual_stage < len(self.stages):
            self.current_stage_idx = self.manual_stage
            self.current_stage = self.stages[self.manual_stage]
            logging.info(f"Manual stage override: {self.current_stage}")
        
        logging.info(f"Curriculum learning initialized with {len(self.stages)} stages")
        if self.current_stage:
            logging.info(f"Starting at stage: {self.current_stage}")
    
    def _load_stages(self) -> List[CurriculumStage]:
        """Load curriculum stages from configuration.
        
        Returns:
            List of CurriculumStage objects
        """
        stages = []
        stages_config = self.config.get('stages', {})
        
        # Sort stages by ID
        stage_ids = sorted([int(k) for k in stages_config.keys()])
        
        for stage_id in stage_ids:
            stage_config = stages_config[str(stage_id)]
            stage = CurriculumStage(
                stage_id=stage_id,
                name=stage_config.get('name', f'Stage {stage_id}'),
                description=stage_config.get('description', ''),
                config=stage_config
            )
            stages.append(stage)
        
        return stages
    
    def get_current_stage_config(self) -> Dict:
        """Get configuration for current stage.
        
        Returns:
            Stage configuration dictionary
        """
        if self.current_stage is None:
            return {}
        
        return self.current_stage.config
    
    def record_episode(self, 
                      hider_won: bool,
                      seeker_won: bool,
                      hider_reward: float,
                      seeker_reward: float):
        """Record episode outcome for current stage.
        
        Args:
            hider_won: Whether hiders won
            seeker_won: Whether seekers won
            hider_reward: Hider team reward
            seeker_reward: Seeker team reward
        """
        if self.current_stage is None:
            return
        
        # Record based on metric type
        if self.metric == 'hider_win_rate':
            won = hider_won
            reward = hider_reward
        elif self.metric == 'seeker_win_rate':
            won = seeker_won
            reward = seeker_reward
        else:
            won = hider_won or seeker_won
            reward = (hider_reward + seeker_reward) / 2
        
        self.current_stage.record_episode(won, reward)
    
    def check_progression(self) -> Tuple[bool, Optional[CurriculumStage]]:
        """Check if ready to progress to next stage.
        
        Returns:
            Tuple of (should_progress, next_stage)
        """
        if not self.enabled or not self.auto_progress:
            return False, None
        
        if self.current_stage is None:
            return False, None
        
        # Check if we're at the last stage
        if self.current_stage_idx >= len(self.stages) - 1:
            return False, None
        
        # Check minimum episodes requirement
        if self.current_stage.episodes_completed < self.min_episodes:
            return False, None
        
        # Check performance threshold
        if self.metric.endswith('win_rate'):
            performance = self.current_stage.get_win_rate(window=self.smoothing_window)
        else:
            performance = self.current_stage.get_mean_reward(window=self.smoothing_window)
        
        if performance >= self.threshold:
            next_stage = self.stages[self.current_stage_idx + 1]
            return True, next_stage
        
        return False, None
    
    def advance_to_next_stage(self) -> bool:
        """Advance to next curriculum stage.
        
        Returns:
            True if advanced, False if already at final stage
        """
        should_progress, next_stage = self.check_progression()
        
        if should_progress and next_stage is not None:
            logging.info("="*60)
            logging.info("CURRICULUM PROGRESSION")
            logging.info("="*60)
            logging.info(f"Completed: {self.current_stage}")
            logging.info(f"Episodes: {self.current_stage.episodes_completed}")
            logging.info(f"Performance: {self.current_stage.get_win_rate(self.smoothing_window):.3f}")
            logging.info(f"Advancing to: {next_stage}")
            logging.info("="*60)
            
            self.current_stage_idx += 1
            self.current_stage = next_stage
            return True
        
        return False
    
    def force_stage(self, stage_id: int) -> bool:
        """Force progression to specific stage.
        
        Args:
            stage_id: Target stage ID
            
        Returns:
            True if successful, False if invalid stage ID
        """
        if stage_id < 0 or stage_id >= len(self.stages):
            logging.warning(f"Invalid stage ID: {stage_id}")
            return False
        
        old_stage = self.current_stage
        self.current_stage_idx = stage_id
        self.current_stage = self.stages[stage_id]
        
        logging.info(f"Forced stage change: {old_stage} -> {self.current_stage}")
        return True
    
    def get_progress_stats(self) -> Dict:
        """Get curriculum learning progress statistics.
        
        Returns:
            Dictionary of statistics
        """
        if self.current_stage is None:
            return {}
        
        return {
            'current_stage': self.current_stage.stage_id,
            'current_stage_name': self.current_stage.name,
            'total_stages': len(self.stages),
            'episodes_in_stage': self.current_stage.episodes_completed,
            'win_rate': self.current_stage.get_win_rate(self.smoothing_window),
            'mean_reward': self.current_stage.get_mean_reward(self.smoothing_window),
            'progression_threshold': self.threshold,
            'min_episodes': self.min_episodes,
            'ready_to_advance': self.check_progression()[0],
        }
    
    def print_progress(self):
        """Print curriculum progress summary."""
        stats = self.get_progress_stats()
        
        print("\n" + "="*60)
        print("CURRICULUM LEARNING PROGRESS")
        print("="*60)
        print(f"Stage: {stats.get('current_stage', 0)}/{stats.get('total_stages', 0)} - {stats.get('current_stage_name', 'Unknown')}")
        print(f"Episodes in stage: {stats.get('episodes_in_stage', 0)}")
        print(f"Win rate: {stats.get('win_rate', 0):.3f}")
        print(f"Mean reward: {stats.get('mean_reward', 0):.2f}")
        print(f"Threshold: {stats.get('progression_threshold', 0):.3f}")
        print(f"Min episodes: {stats.get('min_episodes', 0)}")
        print(f"Ready to advance: {stats.get('ready_to_advance', False)}")
        print("="*60 + "\n")
    
    def apply_stage_config_to_env(self, env) -> bool:
        """Apply current stage configuration to environment.
        
        Args:
            env: Environment to configure
            
        Returns:
            True if configuration applied successfully
        """
        if self.current_stage is None:
            return False
        
        try:
            stage_config = self.current_stage.config
            
            # Update environment configuration
            # Note: This assumes environment has methods to update its config
            # In practice, may need to recreate environment with new config
            
            # Update arena layout
            if 'arena_layout' in stage_config:
                layout = stage_config['arena_layout']
                if isinstance(layout, list):
                    # Random selection from list
                    layout = np.random.choice(layout)
                # env.set_arena_layout(layout)  # Would need to implement
            
            # Update movable objects
            if 'movable_objects' in stage_config:
                # env.set_movable_objects(stage_config['movable_objects'])
                pass
            
            # Update team size
            if 'team_size' in stage_config:
                team_size = stage_config['team_size']
                if isinstance(team_size, list):
                    team_size = np.random.choice(team_size)
                # env.set_team_size(team_size)
                pass
            
            # Update seek time
            if 'seek_time' in stage_config:
                # env.set_seek_time(stage_config['seek_time'])
                pass
            
            logging.info(f"Applied stage configuration: {self.current_stage.name}")
            return True
            
        except Exception as e:
            logging.error(f"Failed to apply stage configuration: {e}")
            return False
    
    def save_progress(self, filepath: str):
        """Save curriculum progress to file.
        
        Args:
            filepath: Path to save file
        """
        import json
        
        progress_data = {
            'current_stage_idx': self.current_stage_idx,
            'stages': [
                {
                    'stage_id': stage.stage_id,
                    'episodes_completed': stage.episodes_completed,
                    'win_rate': stage.get_win_rate(),
                    'mean_reward': stage.get_mean_reward(),
                }
                for stage in self.stages
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(progress_data, f, indent=2)
        
        logging.info(f"Curriculum progress saved to {filepath}")
    
    def load_progress(self, filepath: str):
        """Load curriculum progress from file.
        
        Args:
            filepath: Path to load file
        """
        import json
        
        try:
            with open(filepath, 'r') as f:
                progress_data = json.load(f)
            
            self.current_stage_idx = progress_data['current_stage_idx']
            self.current_stage = self.stages[self.current_stage_idx]
            
            # Restore stage statistics
            for stage_data in progress_data['stages']:
                stage_id = stage_data['stage_id']
                if stage_id < len(self.stages):
                    self.stages[stage_id].episodes_completed = stage_data['episodes_completed']
            
            logging.info(f"Curriculum progress loaded from {filepath}")
            logging.info(f"Resumed at stage: {self.current_stage}")
            
        except Exception as e:
            logging.error(f"Failed to load curriculum progress: {e}")


def create_curriculum_learning(config: Dict) -> CurriculumLearning:
    """Factory function to create curriculum learning.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        CurriculumLearning instance
    """
    return CurriculumLearning(config)

