# Architecture Overview

This document provides a detailed overview of the Hide and Seek RL system architecture.

## System Components

### 1. Webots Simulation Layer

**Location**: `RL_Drones/`

#### Supervisor Controller
- **File**: `controllers/hide_seek_supervisor/supervisor.py`
- **Purpose**: Central game manager
- **Responsibilities**:
  - Agent spawning and lifecycle management
  - Game phase control (prep → seek → finished)
  - Collision detection and catch mechanics
  - Object state management (locked/unlocked)
  - Observation collection from all agents
  - Action execution
  - Reward computation coordination

#### Arena Layouts
- **Files**: `worlds/hide_seek_main.wbt`, `arena_layout_2.wbt`, `arena_layout_3.wbt`
- **Features**:
  - Layout 1: Open with strategic walls
  - Layout 2: Room-based maze structure
  - Layout 3: Multi-level with platforms
  - Configurable arena size (24x15x4 meters)
  - Spawn zones for each team
  - Ceiling boundaries

#### Proto Definitions
- **EnhancedMavic2Pro**: Drone with sensors
  - 8-ray distance sensors (360° coverage)
  - Forward-facing camera (80° FOV, 64x64)
  - Gripper mechanism
  - Emitter/Receiver for communication
  - Touch sensors for collision detection

- **MovableBox**: Physics-enabled obstacles
  - Mass: 2kg
  - Lockable/unlockable state
  - Visual indicators
  - Touch sensors

- **MovableRamp**: Strategic positioning
  - Mass: 3kg
  - Angled surface for elevation
  - Lockable state

### 2. RL Environment Layer

**Location**: `src/environment/`

#### Gymnasium Environment
- **File**: `hide_seek_env.py`
- **Class**: `HideSeekEnv(gym.Env)`
- **Interface**:
  ```python
  obs, info = env.reset()
  obs, rewards, terminated, truncated, info = env.step(actions)
  ```
- **Communication**: Socket/shared memory with Webots supervisor
- **Multi-agent**: Separate observations and actions for hiders and seekers

#### Observation Processing
- **File**: `observation_space.py`
- **Class**: `ObservationProcessor`
- **Modes**:
  - **Simplified**: Position, velocity, sensors, visible entities
  - **Vision**: Camera images + proprioceptive
  - **Hybrid**: Both combined
- **Features**:
  - Normalization to [-1, 1]
  - Frame stacking (4 frames default)
  - Visibility masking (perception range)
  - Relative coordinates

#### Reward Shaping
- **File**: `reward_shaper.py`
- **Class**: `RewardShaper`
- **Hider Rewards**:
  - Survival: +0.01 per timestep, +10 episode
  - Distance from seekers: +0.005
  - Behind cover: +0.02
  - Caught: -10
  - Object use: +1 to +2
- **Seeker Rewards**:
  - Catch hider: +10
  - Catch all: +50
  - Approach: +0.01
  - Time penalty: -0.01
- **Intrinsic**: Curiosity-driven exploration

### 3. Agent Layer

**Location**: `src/agents/`

#### Policy Networks
- **File**: `network_architectures.py`
- **Architectures**:
  - **MLP**: 3-layer [256, 256, 128]
  - **LSTM**: For temporal dependencies
  - **CNN**: For vision-based observations
  - **Attention**: For multi-agent coordination

#### PPO Agent
- **File**: `ppo_agent.py`
- **Algorithm**: Proximal Policy Optimization
- **Features**:
  - Actor-Critic architecture
  - Shared encoder option
  - Separate policies for teams
  - GAE for advantage estimation
  - Entropy regularization

### 4. Training Infrastructure

**Location**: `src/training/`

#### Trainer
- **File**: `trainer.py`
- **Class**: `HideSeekTrainer`
- **Workflow**:
  1. Initialize environment and agents
  2. Collect rollouts (parallel environments)
  3. Compute advantages
  4. Update policies (multiple epochs)
  5. Evaluate periodically
  6. Save checkpoints
- **Parallelization**: 8-16 environments
- **Batch size**: 4096 timesteps

#### Multi-Agent Coordination
- **File**: `multi_agent_coordinator.py`
- **Approach**: CTDE (Centralized Training, Decentralized Execution)
- **Features**:
  - Parameter sharing within teams
  - Opponent policy pool
  - Self-play mechanism
  - Independent learning option

#### Curriculum Learning
- **File**: `curriculum_learning.py`
- **Stages**:
  1. Open arena, basic chase
  2. Static obstacles
  3. Movable objects
  4. Multiple layouts
  5. Larger teams
- **Progression**: Based on win rate threshold

### 5. Utilities

**Location**: `src/utils/`

#### Logger
- **File**: `logger.py`
- **Backends**:
  - TensorBoard: Scalars, histograms
  - WandB: Cloud sync, artifacts
  - File logging: Detailed debug info
  - Console: Progress bars (tqdm)

#### Metrics
- **File**: `metrics.py`
- **Class**: `MetricsTracker`
- **Tracked Metrics**:
  - Episode: Rewards, lengths, win rates
  - Training: Losses, entropy, KL divergence
  - Performance: FPS, timesteps/sec
  - Emergent: Tool use, coordination events

### 6. Configuration System

**Location**: `config/`

#### YAML Configs
- **environment.yaml**: Arena, agents, game rules
- **training.yaml**: Hyperparameters, training settings
- **agents.yaml**: Agent-specific configurations

#### Config Loading
- Hierarchical: Default → File → Runtime overrides
- Type checking and validation
- Environment variable support

## Data Flow

### Training Loop

```
1. Environment Reset
   Webots Supervisor ← reset() ← Gym Env
   
2. Observation Collection
   Supervisor → sensors, positions, game state
   → ObservationProcessor → normalized obs
   → RL Agent
   
3. Action Selection
   RL Agent (policy network) → actions
   → Gym Env → Supervisor
   
4. Environment Step
   Supervisor: apply actions, step physics
   → check catches, collisions
   → collect new observations
   
5. Reward Computation
   RewardShaper: compute per-agent rewards
   → team rewards
   
6. Learning Update
   Trainer: collect experience
   → compute advantages (GAE)
   → PPO update (policy + value)
   → log metrics
   
7. Checkpoint & Eval
   Periodically: save model, evaluate
   → Logger: TensorBoard, WandB
```

### Communication Protocols

#### Webots ↔ Python
- **Method**: Socket communication or shared memory
- **Format**: JSON or binary (msgpack)
- **Messages**:
  - `RESET`: Initialize new episode
  - `STEP`: Execute actions
  - `GET_OBS`: Request observations
  - `GET_STATE`: Request game state

#### Agent ↔ Environment
- **Interface**: Gymnasium API
- **Observations**: Dict of numpy arrays
- **Actions**: Dict with continuous + discrete
- **Info**: Additional metadata

## Performance Optimizations

### Simulation
- **Fast mode**: Webots `--mode=fast`
- **Headless**: `--no-rendering` for training
- **Batch stepping**: Multiple timesteps per communication
- **Caching**: Precompute visibility, distances

### Training
- **Vectorized environments**: 8-16 parallel instances
- **Mixed precision**: FP16 training
- **Gradient accumulation**: Larger effective batch size
- **Model compilation**: PyTorch 2.0 `torch.compile()`

### Memory
- **Frame stacking**: Efficient circular buffer
- **Observation pooling**: Reuse arrays
- **Replay buffer**: Off-policy option
- **Checkpointing**: Keep only N best models

## Scalability

### Horizontal Scaling
- **Multi-node training**: Ray/RLlib distributed
- **Environment sharding**: Different nodes run different envs
- **Parameter server**: Centralized policy updates

### Vertical Scaling
- **GPU utilization**: Batch policy inference
- **CPU cores**: Parallel rollout collection
- **Memory**: Efficient data structures

## Extension Points

### Adding New Agents
1. Create agent class in `src/agents/`
2. Implement `select_action()` and `update()`
3. Register in training config

### Adding New Rewards
1. Extend `RewardShaper` class
2. Add reward computation logic
3. Update config with reward weights

### Adding New Observations
1. Modify `ObservationProcessor`
2. Update observation space definition
3. Adjust network input dimensions

### Adding New Arenas
1. Create `.wbt` file in `RL_Drones/worlds/`
2. Add layout configuration
3. Update environment config

## Testing Strategy

### Unit Tests
- **Environment**: Gym API compliance
- **Observation**: Space bounds, normalization
- **Reward**: Correctness, consistency
- **Agent**: Network forward/backward

### Integration Tests
- **End-to-end**: Full training run (100 episodes)
- **Multi-agent**: Coordination verification
- **Webots**: Supervisor communication
- **Checkpointing**: Save/load models

### Performance Tests
- **FPS benchmarking**: Measure throughput
- **Memory profiling**: Detect leaks
- **Scaling tests**: Parallel environment efficiency

## Monitoring

### Real-time
- **TensorBoard**: Live training metrics
- **Console**: Progress bars, recent stats
- **Webots GUI**: Visual debugging

### Post-training
- **Logs**: Detailed timestamped records
- **Checkpoints**: Model snapshots
- **Videos**: Replay interesting episodes
- **Analysis**: Jupyter notebooks

## Security & Safety

### Sandboxing
- Webots runs in isolated process
- No direct file system access from RL agent
- Network communication limited

### Resource Limits
- Max memory per environment
- Max timesteps per episode
- Timeout for stuck simulations

### Error Handling
- Graceful degradation on crashes
- Automatic checkpoint recovery
- Exception logging and alerts

## Future Enhancements

### Planned Features
- [ ] Vision-based observations (CNN)
- [ ] Attention mechanisms for coordination
- [ ] Hierarchical RL for complex strategies
- [ ] Transfer learning across environments
- [ ] Human-in-the-loop training
- [ ] Real-world deployment (real drones)

### Research Directions
- Emergent communication protocols
- Tool invention and creativity
- Long-term strategic planning
- Opponent modeling and theory of mind
- Scalability to 10v10+ teams

## References

- OpenAI Hide and Seek: [Blog Post](https://openai.com/blog/emergent-tool-use/)
- PPO Algorithm: [Paper](https://arxiv.org/abs/1707.06347)
- Webots Documentation: [Docs](https://cyberbotics.com/doc/guide/index)
- Stable-Baselines3: [GitHub](https://github.com/DLR-RM/stable-baselines3)

