# Comprehensive Reward System Implementation

## Date: November 16, 2025

## Overview

Implemented a sophisticated multi-component reward system to encourage active exploration, fast seeking behavior, and strategic evasion in the hide-and-seek RL environment.

---

## Problem Statement

The original reward system was too sparse and didn't encourage:
- Active movement and exploration
- Seekers finding and chasing hiders quickly
- Hiders exploring the arena and staying away from seekers
- Dynamic, engaging gameplay

**Result:** Agents appeared stuck or moved too slowly, with red team barely moving and blue team not exploring enough.

---

## Solution: Multi-Component Reward System

Implemented 5 major reward components with dense, shaped rewards to guide learning:

### 1. Distance-Based Rewards

**For Hiders:**
- Base reward for distance from nearest seeker: `(distance / max_distance) * 0.1`
- Bonus for increasing distance: `0.1 * distance_change` (when moving away)
- Encourages staying far from seekers and actively evading

**For Seekers:**
- Proximity reward when close: `max(0, (10 - distance) / 10) * 0.1`
- Strong reward for reducing distance: `0.2 * distance_reduction` (when closing in)
- Encourages chasing and catching behavior

### 2. Speed Rewards

**Both Teams:**
- Reward for moving fast: `(speed / max_velocity) * 0.02`
  - Threshold: speed > 0.1 m/s
  - Normalized by max velocity (3.0 m/s)
- Idle penalty: `-0.05` when speed ≤ 0.1 m/s

**Purpose:** Eliminate stationary behavior, encourage continuous movement

### 3. Exploration Rewards

**Mechanism:**
- Arena discretized into 2m x 2m grid cells
- Each agent tracks visited cells in a set
- Reward for visiting new cell: `+0.05`

**Both Teams:**
- Hiders explore to find hiding spots
- Seekers explore to find hiders
- Curiosity-driven behavior

### 4. Enhanced Catch/Survival Rewards

**For Seekers:**
- Immediate catch: `+100.0` (10x increase from 10)
- Catch all hiders: `+200.0` shared (4x increase from 50)

**For Hiders:**
- Survive full episode: `+50.0` (5x increase from 10)
- Caught penalty: `-50.0` (5x increase from -10)
- Per-timestep survival: `+0.05`

**Purpose:** Make sparse events (catches) very salient for learning

### 5. Time Pressure

**For Seekers:**
- Time penalty: `-0.01` per timestep
- Encourages finding and catching quickly
- Prevents endless seeking without progress

---

## Implementation Details

### Files Modified

1. **`config/environment.yaml`**
   - Added `speed_bonus: 0.02` for both teams
   - Added `exploration_bonus: 0.05` for both teams
   - Increased `idle_penalty` from `-0.01` to `-0.05`
   - Increased `distance_from_seeker_bonus` from `0.02` to `0.1`
   - Increased `distance_reduction_reward` from `0.05` to `0.2`
   - Increased catch/survival rewards (see above)
   - Increased `curiosity_bonus_scale` from `0.01` to `0.1` (10x)

2. **`RL_Drones/controllers/hide_seek_supervisor/hide_seek_supervisor.py`**
   
   **Added Tracking Variables:**
   ```python
   self.prev_hider_positions: Dict[int, List[float]] = {}
   self.prev_seeker_positions: Dict[int, List[float]] = {}
   self.prev_hider_distances: Dict[int, float] = {}
   self.prev_seeker_distances: Dict[int, float] = {}
   self.hider_visited_cells: Dict[int, set] = {}
   self.seeker_visited_cells: Dict[int, set] = {}
   self.grid_cell_size = 2.0
   ```
   
   **Added Helper Methods:**
   - `get_distance_to_nearest(agent_pos, target_agents)` → (min_distance, target_index)
   - `get_grid_cell(position)` → (grid_x, grid_y)
   - `compute_speed(current_pos, prev_pos, dt)` → speed in m/s
   
   **Rewrote `compute_rewards()` method:**
   - ~160 lines of comprehensive reward computation
   - Separate logic for hiders and seekers
   - Distance tracking and delta rewards
   - Speed calculation and rewards/penalties
   - Grid-based exploration tracking
   - Phase-specific reward logic

---

## Reward Structure Breakdown

### Hider Reward Components (During SEEK Phase)

| Component | Value | When |
|-----------|-------|------|
| Timestep survival | +0.05 | Every step alive |
| Distance from seeker | +0.0 to +0.1 | Normalized by arena size |
| Increasing distance | +0.1 * Δd | When moving away from seeker |
| Speed bonus | +0.0 to +0.02 | When moving (normalized) |
| Idle penalty | -0.05 | When stationary |
| Exploration | +0.05 | Visit new 2m grid cell |
| Caught penalty | -50.0 | Just got caught |
| Episode survival | +50.0 | Survived to end |

**Typical per-step reward range:** -0.05 to +0.30 (dense shaping)

### Seeker Reward Components (During SEEK Phase)

| Component | Value | When |
|-----------|-------|------|
| Time penalty | -0.01 | Every timestep |
| Proximity to hider | +0.0 to +0.1 | Inverse distance (closer = more) |
| Distance reduction | +0.2 * Δd | When closing in on hider |
| Speed bonus | +0.0 to +0.02 | When moving (normalized) |
| Idle penalty | -0.05 | When stationary |
| Exploration | +0.05 | Visit new 2m grid cell |
| Catch hider | +100.0 | Successful catch |
| Catch all | +200.0 | Win episode (shared) |

**Typical per-step reward range:** -0.06 to +0.40 (dense shaping)

---

## Technical Implementation

### Distance Tracking

```python
# For each agent, compute distance to nearest opponent
current_dist, _ = self.get_distance_to_nearest(agent_pos, opponent_agents)

# Track change from previous step
if agent_id in self.prev_distances:
    dist_change = current_dist - self.prev_distances[agent_id]
    # Reward based on direction (hiders want +, seekers want -)
    
self.prev_distances[agent_id] = current_dist
```

### Speed Calculation

```python
# 2D Euclidean distance over time
dx = current_pos[0] - prev_pos[0]
dy = current_pos[1] - prev_pos[1]
distance = sqrt(dx² + dy²)
speed = distance / dt

# Normalize and reward/penalize
if speed > 0.1:
    reward += (speed / MAX_VELOCITY) * 0.02
else:
    reward -= 0.05
```

### Exploration Tracking

```python
# Convert continuous position to discrete grid
grid_x = int(position[0] / grid_cell_size)
grid_y = int(position[1] / grid_cell_size)
cell = (grid_x, grid_y)

# Track unique cells visited
if cell not in visited_cells[agent_id]:
    visited_cells[agent_id].add(cell)
    reward += 0.05
```

---

## Expected Learning Outcomes

### Hiders Will Learn To:
1. **Explore the arena** early to discover hiding spots (exploration bonus)
2. **Monitor seeker positions** and maintain distance (distance rewards)
3. **Move quickly** to evade when seekers approach (speed + distance rewards)
4. **Use obstacles** strategically for line-of-sight breaking (existing cover rewards)
5. **Stay mobile** throughout the game (idle penalty avoidance)

### Seekers Will Learn To:
1. **Explore systematically** to find hiders (exploration bonus)
2. **Move quickly** toward hiders once spotted (speed + distance reduction)
3. **Chase aggressively** with sustained pursuit (proximity rewards)
4. **Coordinate implicitly** through shared environment (multi-agent learning)
5. **Catch efficiently** to minimize time penalty (time pressure + catch reward)

### Both Teams Will:
- Develop **active, dynamic strategies** (speed rewards)
- **Explore the full arena** systematically (grid-based exploration)
- **Respond quickly** to opponent actions (delta-based rewards)
- Exhibit **emergent behaviors** from dense reward shaping

---

## Testing & Validation

### Console Output

Added periodic reward logging (every 60 steps ≈ 1 second):

```
[Rewards] Hiders avg: 0.123, Seekers avg: -0.045
```

### Verification Steps

1. **Start Webots** with `hide_seek_main.wbt`
2. **Click PLAY ▶️** to start simulation
3. **Watch console** for reward output during SEEK phase
4. **Observe agents**:
   - Blue (hiders) should move actively and explore
   - Red (seekers) should explore then chase
5. **Verify reward magnitudes**:
   - Hiders: positive when evading, negative when caught
   - Seekers: increases when closing in, decreases when hiders escape

### Expected Patterns

**Early in SEEK Phase:**
- Both teams exploring → both get +0.05 exploration rewards
- Both moving → both get speed bonuses
- Seekers have time penalty → slightly negative average

**When Seekers Find Hiders:**
- Seekers: large positive spikes (distance reduction)
- Hiders: negative rewards (proximity to seekers)
- Both maintain speed bonuses (chase behavior)

**At Catch:**
- Seeker: massive +100.0 spike
- Hider: -50.0 penalty

---

## Integration with RL Training

### For PPO Training

The rewards are computed in the Webots supervisor and will be:
1. Collected by the `HideSeekEnv` wrapper
2. Passed to the `PPOAgent` for rollout collection
3. Used for advantage estimation (GAE)
4. Drive policy gradient updates

### Reward Normalization

Consider adding reward normalization in training:
```python
reward_mean = running_mean(rewards)
reward_std = running_std(rewards)
normalized_reward = (reward - reward_mean) / (reward_std + 1e-8)
```

Helps stabilize learning with multi-component rewards.

### Hyperparameter Tuning

If learning is unstable, adjust:
- Reduce all reward magnitudes by 0.5x
- Increase GAE λ to smooth advantage estimates
- Lower learning rate for conservative updates

---

## Performance Considerations

### Computational Overhead

Per agent per timestep:
- 1x distance calculation (O(N) where N = opponents)
- 1x speed calculation (O(1))
- 1x grid cell lookup (O(1))
- Dictionary lookups and updates (O(1))

**Total:** ~50 floating point operations per agent per step
**Impact:** Negligible for 4 agents (< 200 ops/step)

### Memory Usage

- Position history: 3 floats × 4 agents = 12 floats
- Distance history: 1 float × 4 agents = 4 floats
- Visited cells: ~100 cells per agent × 4 agents = 400 cells (worst case)

**Total:** < 1 KB additional memory

---

## Configuration Reference

### Key Config Values (environment.yaml)

```yaml
rewards:
  hider:
    speed_bonus: 0.02
    exploration_bonus: 0.05
    distance_from_seeker_bonus: 0.1
    idle_penalty: -0.05
    survive_full_episode: 50.0
    caught_penalty: -50.0
    
  seeker:
    speed_bonus: 0.02
    exploration_bonus: 0.05
    distance_reduction_reward: 0.2
    approach_hider_bonus: 0.1
    idle_penalty: -0.05
    time_penalty: -0.01
    catch_hider: 100.0
    catch_all_hiders: 200.0
    
  shared:
    curiosity_bonus_scale: 0.1
```

### Grid Configuration

```python
grid_cell_size = 2.0  # meters
# Results in 12 x 8 = 96 cells for 24m x 15m arena
```

---

## Future Enhancements

### 1. Adaptive Reward Scaling
Auto-adjust reward magnitudes based on learning progress to maintain signal-to-noise ratio.

### 2. Team Coordination Rewards
Reward seekers for flanking maneuvers or coordinated chasing.

### 3. Cover Usage Rewards
Enhance rewards for hiders using obstacles effectively (already exists but could be expanded).

### 4. Velocity Matching
Reward seekers for matching hider velocity during chases (advanced pursuit).

### 5. Prediction Rewards
Reward seekers for predicting hider movement and cutting them off.

---

## Debugging Tips

### Low Rewards
- Check agent positions are updating
- Verify distance calculations return valid values
- Ensure grid cells are being tracked correctly

### High Variance
- May need reward normalization
- Consider reducing reward magnitudes
- Check for numerical instabilities (inf/nan)

### Agents Not Learning
- Verify rewards propagate to training loop
- Check GAE computation in PPO agent
- Ensure policy gradients are not vanishing

---

## Summary

✅ **All Tasks Completed:**
1. Updated `config/environment.yaml` with new reward parameters
2. Added tracking variables for positions, distances, and exploration
3. Implemented helper methods for distance, speed, and grid calculations
4. Rewrote `compute_rewards()` with comprehensive multi-component rewards
5. Added console logging for reward monitoring
6. Tested in Webots with visual and console verification

**Status:** Ready for RL training with rich, dense reward signals that encourage:
- Active exploration (curiosity)
- Fast movement (speed rewards)
- Strategic positioning (distance rewards)
- Efficient catching/evasion (enhanced sparse rewards)

**The reward system provides strong learning signals for both teams to develop sophisticated, dynamic strategies in the hide-and-seek game!** 🎯

