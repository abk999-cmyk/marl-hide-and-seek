"""Comprehensive logging system for training.

Supports multiple backends:
- Console logging with tqdm progress bars
- TensorBoard for scalar/histogram metrics
- Weights & Biases for cloud sync
- File logging for detailed debug info
"""

import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: TensorBoard not available")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: WandB not available")


class TrainingLogger:
    """Multi-backend logger for training."""
    
    def __init__(self, config: Optional[Dict] = None, run_name: Optional[str] = None):
        """Initialize logger with configuration.
        
        Args:
            config: Logging configuration dictionary
            run_name: Name for this training run
        """
        self.config = config or {}
        self.run_name = run_name or self._generate_run_name()
        
        # Create logs directory
        self.log_dir = Path(self.config.get('log_dir', 'logs'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup file logging
        self._setup_file_logging()
        
        # Setup TensorBoard
        self.tensorboard_writer = None
        if self.config.get('tensorboard', {}).get('enabled', True) and TENSORBOARD_AVAILABLE:
            self._setup_tensorboard()
        
        # Setup WandB
        self.wandb_enabled = False
        if self.config.get('wandb', {}).get('enabled', False) and WANDB_AVAILABLE:
            self._setup_wandb()
        
        # Metrics storage
        self.metrics_history = {}
        self.step_count = 0
        
        logging.info(f"Training logger initialized for run: {self.run_name}")
    
    def _generate_run_name(self) -> str:
        """Generate unique run name with timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"hideseek_{timestamp}"
    
    def _setup_file_logging(self):
        """Setup file logging."""
        log_file = self.log_dir / f"{self.run_name}.log"
        
        # Configure logging
        log_level = getattr(logging, self.config.get('file_logging', {}).get('level', 'INFO'))
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        logging.info(f"File logging initialized: {log_file}")
    
    def _setup_tensorboard(self):
        """Setup TensorBoard logging."""
        tb_config = self.config.get('tensorboard', {})
        tb_dir = Path(tb_config.get('log_dir', 'logs/tensorboard')) / self.run_name
        tb_dir.mkdir(parents=True, exist_ok=True)
        
        self.tensorboard_writer = SummaryWriter(str(tb_dir))
        logging.info(f"TensorBoard logging initialized: {tb_dir}")
    
    def _setup_wandb(self):
        """Setup Weights & Biases logging."""
        wandb_config = self.config.get('wandb', {})
        
        try:
            wandb.init(
                project=wandb_config.get('project', 'hide-seek-rl'),
                entity=wandb_config.get('entity'),
                name=wandb_config.get('name') or self.run_name,
                group=wandb_config.get('group'),
                tags=wandb_config.get('tags', []),
                notes=wandb_config.get('notes'),
                config=self.config,
                save_code=wandb_config.get('save_code', True),
            )
            self.wandb_enabled = True
            logging.info("WandB logging initialized")
        except Exception as e:
            logging.warning(f"Failed to initialize WandB: {e}")
            self.wandb_enabled = False
    
    def log_scalar(self, name: str, value: float, step: Optional[int] = None):
        """Log a scalar value.
        
        Args:
            name: Metric name
            value: Scalar value
            step: Global step (uses internal counter if None)
        """
        step = step if step is not None else self.step_count
        
        # Store in history
        if name not in self.metrics_history:
            self.metrics_history[name] = []
        self.metrics_history[name].append((step, value))
        
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(name, value, step)
        
        # WandB
        if self.wandb_enabled:
            wandb.log({name: value}, step=step)
    
    def log_scalars(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log multiple scalars at once.
        
        Args:
            metrics: Dictionary of metric_name -> value
            step: Global step
        """
        for name, value in metrics.items():
            self.log_scalar(name, value, step)
    
    def log_histogram(self, name: str, values: np.ndarray, step: Optional[int] = None):
        """Log a histogram of values.
        
        Args:
            name: Histogram name
            values: Array of values
            step: Global step
        """
        step = step if step is not None else self.step_count
        
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        # WandB
        if self.wandb_enabled:
            wandb.log({name: wandb.Histogram(values)}, step=step)
    
    def log_episode(self, episode_data: Dict[str, Any]):
        """Log episode statistics.
        
        Args:
            episode_data: Dictionary with episode metrics
        """
        episode_num = episode_data.get('episode', 0)
        
        # Log key metrics
        metrics_to_log = {
            'episode/total_reward': episode_data.get('total_reward', 0),
            'episode/length': episode_data.get('length', 0),
            'episode/hider_score': episode_data.get('hider_score', 0),
            'episode/seeker_score': episode_data.get('seeker_score', 0),
            'episode/hiders_caught': episode_data.get('hiders_caught', 0),
            'episode/catch_time_avg': episode_data.get('avg_catch_time', 0),
        }
        
        self.log_scalars(metrics_to_log, step=episode_num)
        
        # Log to file
        logging.info(
            f"Episode {episode_num}: "
            f"Reward={metrics_to_log['episode/total_reward']:.2f}, "
            f"Length={metrics_to_log['episode/length']}, "
            f"Hider={metrics_to_log['episode/hider_score']:.1f}, "
            f"Seeker={metrics_to_log['episode/seeker_score']:.1f}"
        )
    
    def log_training_step(self, training_data: Dict[str, Any]):
        """Log training step metrics.
        
        Args:
            training_data: Dictionary with training metrics
        """
        step = training_data.get('step', self.step_count)
        
        metrics = {
            'train/policy_loss': training_data.get('policy_loss', 0),
            'train/value_loss': training_data.get('value_loss', 0),
            'train/entropy': training_data.get('entropy', 0),
            'train/approx_kl': training_data.get('approx_kl', 0),
            'train/clipfrac': training_data.get('clipfrac', 0),
            'train/explained_variance': training_data.get('explained_variance', 0),
            'train/learning_rate': training_data.get('learning_rate', 0),
        }
        
        self.log_scalars(metrics, step=step)
    
    def log_evaluation(self, eval_data: Dict[str, Any]):
        """Log evaluation results.
        
        Args:
            eval_data: Dictionary with evaluation metrics
        """
        step = eval_data.get('step', self.step_count)
        
        metrics = {
            'eval/mean_reward': eval_data.get('mean_reward', 0),
            'eval/std_reward': eval_data.get('std_reward', 0),
            'eval/mean_length': eval_data.get('mean_length', 0),
            'eval/hider_win_rate': eval_data.get('hider_win_rate', 0),
            'eval/seeker_win_rate': eval_data.get('seeker_win_rate', 0),
            'eval/success_rate': eval_data.get('success_rate', 0),
        }
        
        self.log_scalars(metrics, step=step)
        
        logging.info(
            f"Evaluation at step {step}: "
            f"Mean Reward={metrics['eval/mean_reward']:.2f}, "
            f"Hider Win Rate={metrics['eval/hider_win_rate']:.2%}, "
            f"Seeker Win Rate={metrics['eval/seeker_win_rate']:.2%}"
        )
    
    def log_system_metrics(self, system_data: Dict[str, Any]):
        """Log system performance metrics.
        
        Args:
            system_data: Dictionary with system metrics
        """
        step = system_data.get('step', self.step_count)
        
        metrics = {
            'system/fps': system_data.get('fps', 0),
            'system/timesteps_per_sec': system_data.get('timesteps_per_sec', 0),
            'system/cpu_percent': system_data.get('cpu_percent', 0),
            'system/memory_percent': system_data.get('memory_percent', 0),
            'system/gpu_utilization': system_data.get('gpu_utilization', 0),
        }
        
        self.log_scalars(metrics, step=step)
    
    def increment_step(self):
        """Increment internal step counter."""
        self.step_count += 1
    
    def save_checkpoint_metadata(self, checkpoint_path: str, metrics: Dict[str, Any]):
        """Save metadata about a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            metrics: Metrics at checkpoint time
        """
        metadata = {
            'checkpoint_path': checkpoint_path,
            'step': self.step_count,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
        }
        
        logging.info(f"Checkpoint saved: {checkpoint_path}")
        
        if self.wandb_enabled:
            wandb.save(checkpoint_path)
    
    def close(self):
        """Close all logging backends."""
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        if self.wandb_enabled:
            wandb.finish()
        
        logging.info("Logger closed")


class ProgressLogger:
    """Progress tracking with tqdm."""
    
    def __init__(self, total_steps: int, desc: str = "Training"):
        """Initialize progress logger.
        
        Args:
            total_steps: Total number of steps
            desc: Description for progress bar
        """
        try:
            from tqdm import tqdm
            self.pbar = tqdm(total=total_steps, desc=desc)
            self.enabled = True
        except ImportError:
            self.pbar = None
            self.enabled = False
            logging.warning("tqdm not available, progress bar disabled")
    
    def update(self, n: int = 1):
        """Update progress bar.
        
        Args:
            n: Number of steps to increment
        """
        if self.enabled and self.pbar:
            self.pbar.update(n)
    
    def set_postfix(self, **kwargs):
        """Set postfix text with metrics.
        
        Args:
            **kwargs: Key-value pairs to display
        """
        if self.enabled and self.pbar:
            self.pbar.set_postfix(**kwargs)
    
    def close(self):
        """Close progress bar."""
        if self.enabled and self.pbar:
            self.pbar.close()


def setup_logging(log_dir: str = "logs", level: str = "INFO"):
    """Setup basic logging configuration.
    
    Args:
        log_dir: Directory for log files
        level: Logging level
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"training_{timestamp}.log"
    
    logging.basicConfig(
        level=getattr(logging, level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logging.info(f"Logging setup complete: {log_file}")

