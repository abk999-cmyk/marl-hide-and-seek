# Hide and Seek RL Environment

A production-grade multi-agent reinforcement learning environment featuring drones playing hide-and-seek in Webots simulation, inspired by OpenAI's emergent tool use research.

## Overview

This project implements a sophisticated hide-and-seek environment where:
- **Hiders** get a preparation phase to arrange obstacles before seekers are released
- **Seekers** must find and catch all hiders within a time limit
- Agents learn through **PPO-based multi-agent RL** with self-play
- Real-time visualization with intuitive controls and metrics dashboard

## Features

### Environment
- 3 distinct arena layouts with increasing complexity
- Movable objects (boxes and ramps) for strategic positioning
- Realistic physics simulation in Webots
- Support for 2v2 up to 5v5 team configurations

### RL Training
- PPO algorithm with centralized training, decentralized execution (CTDE)
- Curriculum learning from simple to complex scenarios
- Self-play with opponent policy pools
- Comprehensive reward shaping for emergent behaviors

### Visualization
- Real-time Webots simulation during training
- Time control (0.1x to 10x speed)
- Live metrics dashboard with training statistics
- Replay system with video export

## Installation

### Prerequisites
- Python 3.11+
- Webots R2025a or later
- CUDA-capable GPU (recommended for training)

### Setup

1. Clone the repository:
```bash
cd /Users/abhinav/Desktop/Personal\ Projects/RL_ENV
```

2. Create and activate virtual environment:
```bash
python3.11 -m venv .venv311
source .venv311/bin/activate  # On macOS/Linux
```

3. Install dependencies:
```bash
pip install -e .
```

## Quick Start

### Training

**Direct Python Training (RECOMMENDED):**
```bash
source .venv311/bin/activate

# Test with mock Webots (no Webots simulation required)
python train.py --use-mock --episodes 100

# Full training with actual Webots
python train.py --episodes 10000 --team-size 2

# Resume from checkpoint
python train.py --resume models/checkpoint_1000.pth

# Full configuration
python train.py \
  --episodes 10000 \
  --team-size 2 \
  --checkpoint-freq 100 \
  --eval-freq 50 \
  --tensorboard \
  --wandb \
  --run-name my_experiment \
  --device auto
```

**Shell Script:**
```bash
./scripts/train.sh
./scripts/train.sh --resume models/checkpoint_1000.pth
```

### Monitoring Training

**TensorBoard:**
```bash
tensorboard --logdir logs/tensorboard
# Open http://localhost:6006
```

**Weights & Biases:**
- Configure in `config/training.yaml`
- View at wandb.ai

### Evaluation

Evaluate trained models:
```bash
python -m src.training.trainer --config config/training.yaml --eval-only --model models/best_model.pt
```

## Project Structure

```
RL_ENV/
├── config/              # Configuration files (YAML)
├── src/                 # Source code
│   ├── environment/     # Gym environment wrappers
│   ├── agents/          # RL agent implementations
│   ├── training/        # Training infrastructure
│   ├── utils/           # Utilities (logging, metrics)
│   └── ui/              # User interface components
├── RL_Drones/          # Webots simulation files
│   ├── controllers/    # Webots controllers
│   ├── worlds/         # Arena layouts
│   └── protos/         # Robot and object definitions
├── logs/               # Training logs and checkpoints
├── models/             # Saved model weights
├── docs/               # Detailed documentation
└── tests/              # Unit and integration tests
```

## Configuration

Configuration files in `config/` directory:
- `environment.yaml`: Arena settings, agent parameters, game rules
- `training.yaml`: Hyperparameters, training settings
- `agents.yaml`: Agent-specific configurations

## Documentation

Comprehensive documentation available in `docs/`:
- [Installation Guide](docs/installation.md)
- [Training Guide](docs/training.md)
- [Configuration Reference](docs/configuration.md)
- [API Documentation](docs/api.md)

## Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Style
This project follows PEP 8 style guidelines with type hints throughout.

## License

MIT License

## Acknowledgments

Inspired by OpenAI's "Emergent Tool Use From Multi-Agent Autocurricula" research.
Built with Webots, Stable-Baselines3, and Ray RLlib.

## Contact

For questions or issues, please open an issue on GitHub.

