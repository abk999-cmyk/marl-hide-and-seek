"""Training infrastructure for hide and seek RL.

Coordinates the full training pipeline:
- Environment management
- Agent training
- Evaluation
- Checkpointing
- Logging and metrics
"""

from typing import Dict, List, Optional, Any
import os
import yaml
import logging
import time
from pathlib import Path
import numpy as np
import torch

from src.environment.hide_seek_env import HideSeekEnv
from src.agents.ppo_agent import PPOAgent
from src.utils.logger import TrainingLogger, ProgressLogger
from src.utils.metrics import MetricsTracker


class HideSeekTrainer:
    """Main trainer for hide and seek RL."""
    
    def __init__(self, 
                 config_path: Optional[str] = None,
                 env_config_path: Optional[str] = None,
                 run_name: Optional[str] = None):
        """Initialize trainer.
        
        Args:
            config_path: Path to training configuration file
            env_config_path: Path to environment configuration file
            run_name: Name for this training run
        """
        # Load configurations
        self.config = self._load_config(config_path, 'config/training.yaml')
        self.env_config = self._load_config(env_config_path, 'config/environment.yaml')
        
        # Setup logging
        self.run_name = run_name
        self.logger = TrainingLogger(
            config=self.config.get('monitoring', {}),
            run_name=run_name
        )
        
        # Setup metrics tracking
        self.metrics = MetricsTracker(window_size=100)
        
        # Training parameters
        self.total_timesteps = self.config.get('training', {}).get('total_timesteps', 50000000)
        self.n_steps = self.config.get('ppo', {}).get('n_steps', 2048)
        self.eval_frequency = self.config.get('training', {}).get('eval_frequency', 100000)
        self.eval_episodes = self.config.get('training', {}).get('eval_episodes', 50)
        self.checkpoint_frequency = self.config.get('training', {}).get('checkpoint_frequency', 500000)
        
        # Create directories
        self.checkpoint_dir = Path(self.config.get('training', {}).get('checkpoint_dir', 'models/checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize environment
        logging.info("Creating training environment...")
        self.env = HideSeekEnv(
            config_path=env_config_path,
            render_mode=None,  # No rendering during training
            team_size=self.env_config.get('agents', {}).get('team_size', 2)
        )
        
        # Initialize agent
        logging.info("Creating PPO agent...")
        self.agent = PPOAgent(
            observation_space=self.env.observation_space,
            action_space=self.env.action_space,
            config=self.config.get('ppo', {}),
            device=self.config.get('performance', {}).get('device', 'auto')
        )
        
        # Training state
        self.current_timestep = 0
        self.current_episode = 0
        self.best_mean_reward = -np.inf
        
        logging.info("Trainer initialized successfully")
        logging.info(f"Total timesteps: {self.total_timesteps}")
        logging.info(f"Training device: {self.agent.device}")
    
    def _load_config(self, config_path: Optional[str], default_path: str) -> Dict:
        """Load configuration from YAML file.
        
        Args:
            config_path: Optional path to config file
            default_path: Default config path if none provided
            
        Returns:
            Configuration dictionary
        """
        path = config_path or default_path
        
        if not os.path.exists(path):
            logging.warning(f"Config file not found: {path}, using defaults")
            return {}
        
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        
        logging.info(f"Loaded config from: {path}")
        return config
    
    def train(self):
        """Execute main training loop."""
        logging.info("Starting training...")
        
        # Progress tracking
        progress = ProgressLogger(
            total_steps=self.total_timesteps,
            desc="Training"
        )
        
        start_time = time.time()
        last_eval_time = start_time
        last_checkpoint_time = start_time
        
        # Training loop
        while self.current_timestep < self.total_timesteps:
            rollout_start = time.time()
            
            # Collect rollouts
            logging.info(f"Collecting rollouts (step {self.current_timestep})...")
            rollout_buffer = self.agent.collect_rollouts(
                env=self.env,
                n_steps=self.n_steps,
                callback=None
            )
            
            rollout_time = time.time() - rollout_start
            
            # Train agent
            train_start = time.time()
            logging.info("Training agent...")
            train_stats = self.agent.train(rollout_buffer)
            train_time = time.time() - train_start
            
            # Update timestep counter
            self.current_timestep += self.n_steps
            progress.update(self.n_steps)
            
            # Log training metrics
            self.logger.log_training_step({
                'step': self.current_timestep,
                **train_stats
            })
            
            # Record performance metrics
            total_time = rollout_time + train_time
            self.metrics.record_performance(self.n_steps, total_time)
            
            # Log system metrics
            self.logger.log_system_metrics({
                'step': self.current_timestep,
                'fps': self.n_steps / rollout_time,
                'timesteps_per_sec': self.n_steps / total_time,
                'rollout_time': rollout_time,
                'train_time': train_time,
            })
            
            # Update progress bar
            progress.set_postfix(
                loss=f"{train_stats['policy_loss']:.3f}",
                entropy=f"{train_stats['entropy']:.3f}",
                fps=f"{self.n_steps / rollout_time:.1f}"
            )
            
            # Evaluation
            if self.current_timestep - last_eval_time >= self.eval_frequency or self.current_timestep >= self.total_timesteps:
                logging.info("Running evaluation...")
                eval_stats = self.evaluate(n_episodes=self.eval_episodes)
                self.logger.log_evaluation({
                    'step': self.current_timestep,
                    **eval_stats
                })
                last_eval_time = self.current_timestep
                
                # Save best model
                mean_reward = eval_stats.get('mean_reward', -np.inf)
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    best_model_path = self.config.get('training', {}).get('best_model_path', 'models/best_model.pt')
                    Path(best_model_path).parent.mkdir(parents=True, exist_ok=True)
                    self.agent.save(best_model_path)
                    logging.info(f"New best model saved: {best_model_path} (reward: {mean_reward:.2f})")
            
            # Checkpointing
            if self.current_timestep - last_checkpoint_time >= self.checkpoint_frequency:
                checkpoint_path = self.checkpoint_dir / f"checkpoint_{self.current_timestep}.pt"
                self.agent.save(str(checkpoint_path))
                self.logger.save_checkpoint_metadata(
                    str(checkpoint_path),
                    {'timestep': self.current_timestep, **train_stats}
                )
                last_checkpoint_time = self.current_timestep
                
                # Keep only N most recent checkpoints
                self._cleanup_old_checkpoints()
        
        # Final evaluation
        logging.info("Training complete! Running final evaluation...")
        final_eval_stats = self.evaluate(n_episodes=self.eval_episodes)
        self.logger.log_evaluation({
            'step': self.current_timestep,
            **final_eval_stats
        })
        
        # Save final model
        final_model_path = self.checkpoint_dir / "final_model.pt"
        self.agent.save(str(final_model_path))
        
        # Print summary
        total_time = time.time() - start_time
        logging.info("="*60)
        logging.info("TRAINING SUMMARY")
        logging.info("="*60)
        logging.info(f"Total timesteps: {self.current_timestep}")
        logging.info(f"Total time: {total_time/3600:.2f} hours")
        logging.info(f"Final mean reward: {final_eval_stats.get('mean_reward', 0):.2f}")
        logging.info(f"Best mean reward: {self.best_mean_reward:.2f}")
        logging.info(f"Hider win rate: {final_eval_stats.get('hider_win_rate', 0):.2%}")
        logging.info(f"Seeker win rate: {final_eval_stats.get('seeker_win_rate', 0):.2%}")
        logging.info("="*60)
        
        # Close resources
        progress.close()
        self.env.close()
        self.logger.close()
    
    def evaluate(self, n_episodes: int = 50) -> Dict[str, float]:
        """Evaluate current policy.
        
        Args:
            n_episodes: Number of episodes to evaluate
            
        Returns:
            Dictionary of evaluation metrics
        """
        episode_rewards = []
        episode_lengths = []
        hider_wins = []
        seeker_wins = []
        
        for episode in range(n_episodes):
            obs, info = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                # Select action (deterministic for evaluation)
                obs_tensor = self.agent._process_observation(obs)
                action, _, _ = self.agent.select_action(obs_tensor, deterministic=True)
                
                # Step environment
                action_dict = self.agent._process_action(action)
                next_obs, rewards, terminated, truncated, info = self.env.step(action_dict)
                
                # Track metrics
                reward = self.agent._process_rewards(rewards)
                episode_reward += reward
                episode_length += 1
                
                done = terminated or truncated
                obs = next_obs
            
            # Record episode stats
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            # Determine winner (simplified logic)
            # In full implementation, would check actual game outcome
            hider_won = episode_reward > 0  # Placeholder
            seeker_won = not hider_won  # Placeholder
            hider_wins.append(hider_won)
            seeker_wins.append(seeker_won)
        
        # Compute statistics
        eval_stats = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'hider_win_rate': np.mean(hider_wins),
            'seeker_win_rate': np.mean(seeker_wins),
            'success_rate': np.mean(hider_wins),  # From hider perspective
        }
        
        return eval_stats
    
    def _cleanup_old_checkpoints(self):
        """Keep only N most recent checkpoints."""
        keep_checkpoints = self.config.get('training', {}).get('keep_checkpoints', 5)
        
        # Get all checkpoint files
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_*.pt"),
            key=lambda p: int(p.stem.split('_')[1])
        )
        
        # Remove old checkpoints
        if len(checkpoints) > keep_checkpoints:
            for checkpoint in checkpoints[:-keep_checkpoints]:
                checkpoint.unlink()
                logging.info(f"Removed old checkpoint: {checkpoint}")
    
    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        logging.info(f"Resuming from checkpoint: {checkpoint_path}")
        self.agent.load(checkpoint_path)
        
        # Extract timestep from checkpoint name if possible
        try:
            timestep = int(Path(checkpoint_path).stem.split('_')[1])
            self.current_timestep = timestep
            logging.info(f"Resumed from timestep: {timestep}")
        except (ValueError, IndexError):
            logging.warning("Could not extract timestep from checkpoint name")


def main():
    """Main entry point for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train hide and seek RL agents')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to training config file')
    parser.add_argument('--env-config', type=str, default=None,
                       help='Path to environment config file')
    parser.add_argument('--run-name', type=str, default=None,
                       help='Name for this training run')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda', 'mps'],
                       help='Device to use for training')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create trainer
    trainer = HideSeekTrainer(
        config_path=args.config,
        env_config_path=args.env_config,
        run_name=args.run_name
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.resume_from_checkpoint(args.resume)
    
    # Train
    try:
        trainer.train()
    except KeyboardInterrupt:
        logging.info("Training interrupted by user")
        trainer.env.close()
        trainer.logger.close()
    except Exception as e:
        logging.error(f"Training failed with error: {e}", exc_info=True)
        trainer.env.close()
        trainer.logger.close()
        raise


if __name__ == '__main__':
    main()

