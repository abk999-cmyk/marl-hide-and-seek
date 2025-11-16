# Getting Started with Hide and Seek RL

This guide will help you get started with the Hide and Seek reinforcement learning environment.

## Prerequisites

### Required Software

1. **Python 3.11+**
   ```bash
   python3.11 --version
   ```

2. **Webots R2025a**
   - Download from [cyberbotics.com](https://cyberbotics.com/)
   - Install to `/Applications/Webots.app` (macOS) or standard location

3. **CUDA** (Optional, for GPU training)
   - CUDA 11.8+ for PyTorch 2.0+
   - Check with `nvidia-smi`

### System Requirements

- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: NVIDIA GPU with 4GB+ VRAM (optional but recommended)
- **Storage**: 5GB free space
- **OS**: macOS, Linux, or Windows

## Installation

### Quick Setup

```bash
# Navigate to project directory
cd /path/to/RL_ENV

# Run setup script
chmod +x scripts/setup.sh
./scripts/setup.sh
```

The setup script will:
- Create Python virtual environment
- Install all dependencies
- Set up directory structure
- Verify installation

### Manual Setup

If you prefer manual setup:

```bash
# 1. Create virtual environment
python3.11 -m venv .venv311

# 2. Activate environment
source .venv311/bin/activate  # macOS/Linux
# or
.venv311\Scripts\activate  # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Install package
pip install -e .

# 5. Create directories
mkdir -p logs/tensorboard logs/training models/checkpoints
```

## Project Structure

```
RL_ENV/
├── config/              # Configuration files
│   ├── environment.yaml
│   ├── training.yaml
│   └── agents.yaml
├── src/                 # Source code
│   ├── environment/    # Gym environment
│   ├── agents/         # RL agents
│   ├── training/       # Training infrastructure
│   ├── utils/          # Utilities
│   └── ui/             # User interface
├── RL_Drones/          # Webots simulation
│   ├── controllers/    # Webots controllers
│   ├── worlds/         # Arena layouts
│   └── protos/         # Robot/object definitions
├── scripts/            # Helper scripts
├── logs/               # Training logs
├── models/             # Saved models
└── docs/               # Documentation
```

## Basic Usage

### 1. Test the Environment

```python
import gymnasium as gym
from src.environment.hide_seek_env import HideSeekEnv

# Create environment
env = HideSeekEnv(team_size=2, render_mode='human')

# Reset environment
obs, info = env.reset()

# Run a few steps
for _ in range(100):
    # Random actions (replace with your RL agent)
    actions = env.action_space.sample()
    obs, rewards, terminated, truncated, info = env.step(actions)
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

### 2. Training a Model

```bash
# Activate environment
source .venv311/bin/activate

# Start training with default config
python -m src.training.trainer

# Or with custom config
python -m src.training.trainer --config config/training.yaml
```

### 3. Viewing Training Progress

**TensorBoard:**
```bash
tensorboard --logdir logs/tensorboard
# Open http://localhost:6006
```

**Weights & Biases:**
- Configure in `config/training.yaml`
- View at wandb.ai

### 4. Evaluating a Trained Model

```bash
python scripts/evaluate.py --model models/best_model.zip
```

## Configuration

### Environment Configuration

Edit `config/environment.yaml`:

```yaml
agents:
  team_size: 2  # Agents per team (2v2, 3v3, etc.)
  perception_range: 6.0  # Meters
  max_velocity: 1.5

game_rules:
  prep_time: 45  # Seconds for hiders
  seek_time: 240  # Seconds for seekers
  catch_distance: 1.0
```

### Training Configuration

Edit `config/training.yaml`:

```yaml
ppo:
  learning_rate: 3.0e-4
  batch_size: 4096
  n_epochs: 10

training:
  total_timesteps: 50000000
  parallel_envs: 8
  checkpoint_frequency: 500000
```

## Common Tasks

### Change Team Size

```yaml
# config/environment.yaml
agents:
  team_size: 3  # Change from 2v2 to 3v3
```

### Adjust Difficulty

```yaml
# config/environment.yaml
game_rules:
  prep_time: 30  # Reduce prep time
  seek_time: 180  # Reduce seek time
```

### Speed Up Training

```yaml
# config/training.yaml
training:
  parallel_envs: 16  # More parallel environments
  
# Or in code
env = HideSeekEnv(render_mode=None)  # Disable rendering
```

### Enable Curriculum Learning

```yaml
# config/environment.yaml
curriculum:
  enabled: true
  auto_advance: true
```

## Troubleshooting

### Webots Not Found

```bash
# Check Webots installation
ls /Applications/Webots.app

# If not found, download from:
# https://cyberbotics.com/
```

### Import Errors

```bash
# Reinstall dependencies
pip install -r requirements.txt

# Reinstall package
pip install -e .
```

### GPU Not Detected

```bash
# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall PyTorch with CUDA:
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Low FPS During Training

- Reduce `parallel_envs` in training config
- Disable rendering: `render_mode=None`
- Use faster computer or GPU
- Reduce simulation complexity

## Next Steps

1. **Read the tutorials**: See `docs/tutorials/`
2. **Try examples**: Run example scripts in `examples/`
3. **Customize rewards**: Edit `src/environment/reward_shaper.py`
4. **Train your own agent**: Modify network architectures
5. **Create new arenas**: Design custom Webots worlds

## Additional Resources

- [Full Documentation](docs/README.md)
- [API Reference](docs/api.md)
- [Training Guide](docs/training.md)
- [Troubleshooting](docs/troubleshooting.md)

## Getting Help

- Check existing issues on GitHub
- Join our Discord community
- Read the FAQ in `docs/faq.md`

## Quick Reference

```bash
# Setup
./scripts/setup.sh

# Training
python -m src.training.trainer

# Evaluation
python scripts/evaluate.py --model models/best_model.zip

# TensorBoard
tensorboard --logdir logs/tensorboard

# Tests
pytest tests/
```

Happy training! 🎮🤖

