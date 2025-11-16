#!/usr/bin/env python3
"""
Main training script for Hide and Seek RL.

Simplified wrapper around the HideSeekTrainer class with command-line interface.
"""

import argparse
import sys
import os
import logging
from pathlib import Path
import yaml
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from training.trainer import HideSeekTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Hide and Seek RL agents')
    
    # Configuration
    parser.add_argument('--config', type=str, default='config/training.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--env-config', type=str, default='config/environment.yaml',
                       help='Path to environment configuration file')
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=None,
                       help='Number of episodes to train (overrides config)')
    parser.add_argument('--team-size', type=int, default=None,
                       help='Number of agents per team')
    parser.add_argument('--use-mock', action='store_true',
                       help='Use mock Webots connection for testing')
    
    # Checkpoints
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--checkpoint-freq', type=int, default=None,
                       help='Checkpoint frequency in episodes')
    
    # Logging
    parser.add_argument('--run-name', type=str, default=None,
                       help='Name for this training run')
    parser.add_argument('--tensorboard', action='store_true',
                       help='Enable TensorBoard logging')
    parser.add_argument('--wandb', action='store_true',
                       help='Enable Weights & Biases logging')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda', 'mps'],
                       help='Device to use for training')
    
    # Evaluation
    parser.add_argument('--eval-freq', type=int, default=None,
                       help='Evaluation frequency in episodes')
    parser.add_argument('--eval-episodes', type=int, default=None,
                       help='Number of evaluation episodes')
    
    # Advanced
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    parser.add_argument('--disable-curriculum', action='store_true',
                       help='Disable curriculum learning')
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Set random seed if specified
    if args.seed is not None:
        torch.manual_seed(args.seed)
        import numpy as np
        import random
        np.random.seed(args.seed)
        random.seed(args.seed)
        logging.info(f"Set random seed to {args.seed}")
    
    # Load configurations to override specific values
    with open(args.config, 'r') as f:
        training_config = yaml.safe_load(f)
    with open(args.env_config, 'r') as f:
        env_config = yaml.safe_load(f)
    
    # Apply command-line overrides
    if args.episodes is not None:
        training_config['training']['num_episodes'] = args.episodes
    if args.team_size is not None:
        env_config['agents']['team_size'] = args.team_size
    if args.checkpoint_freq is not None:
        training_config['training']['checkpoint_frequency'] = args.checkpoint_freq
    if args.eval_freq is not None:
        training_config['training']['eval_frequency'] = args.eval_freq
    if args.eval_episodes is not None:
        training_config['training']['eval_episodes'] = args.eval_episodes
    if args.disable_curriculum:
        env_config['curriculum']['enabled'] = False
    if args.tensorboard:
        training_config['monitoring']['tensorboard'] = True
    if args.wandb:
        training_config['monitoring']['wandb'] = True
    if args.use_mock:
        env_config['use_mock'] = True
    if args.device != 'auto':
        training_config['device'] = args.device
    
    # Save modified configs temporarily
    temp_config_dir = Path('temp_configs')
    temp_config_dir.mkdir(exist_ok=True)
    
    temp_training_config = temp_config_dir / 'training.yaml'
    temp_env_config = temp_config_dir / 'environment.yaml'
    
    with open(temp_training_config, 'w') as f:
        yaml.dump(training_config, f)
    with open(temp_env_config, 'w') as f:
        yaml.dump(env_config, f)
    
    # Print training info
    logging.info("=" * 80)
    logging.info("HIDE AND SEEK RL - TRAINING")
    logging.info("=" * 80)
    logging.info(f"Training config: {args.config}")
    logging.info(f"Environment config: {args.env_config}")
    logging.info(f"Episodes: {training_config['training'].get('num_episodes', 'unlimited')}")
    logging.info(f"Use mock Webots: {args.use_mock}")
    logging.info(f"Curriculum: {'disabled' if args.disable_curriculum else 'enabled'}")
    if args.run_name:
        logging.info(f"Run name: {args.run_name}")
    logging.info("=" * 80)
    
    # Create and run trainer
    try:
        trainer = HideSeekTrainer(
            config_path=str(temp_training_config),
            env_config_path=str(temp_env_config),
            run_name=args.run_name
        )
        
        # Load checkpoint if resuming
        start_episode = 0
        if args.resume:
            logging.info(f"Loading checkpoint from {args.resume}")
            checkpoint_data = torch.load(args.resume)
            start_episode = checkpoint_data.get('episode', 0)
            logging.info(f"Resuming from episode {start_episode}")
            # Note: Checkpoint loading is handled by trainer
        
        logging.info("Starting training...")
        trainer.train()
        
        logging.info("=" * 80)
        logging.info("TRAINING COMPLETED SUCCESSFULLY")
        logging.info("=" * 80)
        
    except KeyboardInterrupt:
        logging.info("\nTraining interrupted by user")
        
    except Exception as e:
        logging.error(f"Training failed with error: {e}", exc_info=True)
        return 1
    
    finally:
        # Clean up temp configs
        if temp_training_config.exists():
            temp_training_config.unlink()
        if temp_env_config.exists():
            temp_env_config.unlink()
        if temp_config_dir.exists() and not list(temp_config_dir.iterdir()):
            temp_config_dir.rmdir()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
