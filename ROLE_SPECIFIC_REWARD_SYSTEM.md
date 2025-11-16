# Role-Specific Reward System Implementation

## Date: November 16, 2025

## Overview

Completely redesigned the reward system to be highly role-specific, with strong positive incentives for both teams. The previous system had too many penalties and insufficient positive rewards, especially for seekers, causing them to remain inactive.

---

## Problem Analysis

### Previous System Issues

**Seekers (Red Team) Net Rewards:**
```
Base: 0.0
Time penalty: -0.01 (constant drain)
Speed bonus: +0.02 max
Exploration: +0.05 first time, then -0.02 per revisit
Idle penalty: -0.05
Proximity: +0.1 max (only when close)

Net when exploring: 0.0 - 0.01 + 0.02 + 0.05 = +0.06 (first visit)
Net when revisiting: 0.0 - 0.01 + 0.02 - 0.02 = -0.01 (negative!)
Net when idle: 0.0 - 0.01 - 0.05 = -0.06 (very negative)
```

**Result:** After initial exploration, seekers had negative or near-zero rewards, causing them to stop moving.

**Hiders (Blue Team) Net Rewards:**
```
Survival: +0.05
Distance: +0.1 max
Speed: +0.02 max
Exploration: +0.05 first time, then -0.02 per revisit
Idle penalty: -0.05

Net when exploring: 0.05 + 0.1 + 0.02 + 0.05 = +0.22 (first visit)
Net when revisiting: 0.05 + 0.1 + 0.02 - 0.02 = +0.15 (still positive)
```

**Result:** Hiders had moderate positive rewards but not enough to encourage dynamic movement.

---

## New Role-Specific Design Philosophy

### Core Principles

1. **All Active Play Should Be Rewarded Positively**
   - No constant penalties (removed time penalty)
   - Base rewards for being active
   - Strong incentives for role-appropriate behavior

2. **Role-Specific Reward Magnitudes**
   - Seekers need higher rewards (harder task: find and catch)
   - Hiders need balanced rewards (easier task: stay alive)
   - Each role optimizes for different objectives

3. **Minimal Penalties**
   - Penalties only for truly bad behavior (idle, caught)
   - Revisit penalties greatly reduced
   - Allow tactical repositioning and patrolling

4. **Dense Positive Signals**
   - Multiple sources of positive reward every step
   - Gradient towards optimal behavior
   - Clear feedback for good actions

---

## New Seeker Reward Structure

### Components

| Component | Value | Condition | Purpose |
|-----------|-------|-----------|---------|
| Base Activity | +0.1 | Always during SEEK | Encourage active seeking |
| Speed Bonus | 0 to +0.15 | Moving > 0.1 m/s | Reward fast movement |
| Exploration | +0.2 | First visit to cell | Reward systematic search |
| Revisit Penalty | 0 for 3 visits, then -0.01(n-2) | After 3rd visit | Allow patrolling, discourage camping |
| Proximity | 0 to +0.3 | Within 15m of hider | Reward closing in |
| Distance Reduction | +0.5 per meter | When closing gap | Strong reward for pursuit |
| Distance Increase | +0.1 per meter | When moving away | Small penalty for wrong direction |
| Idle Penalty | -0.02 | Speed < 0.1 m/s | Mild discourage idle |
| Catch Bonus | +100 | Catching hider | Huge sparse reward |

### Net Seeker Rewards

**Scenario 1: Exploring (no hiders nearby)**
```
Base: +0.1
Speed (at 80% max): +0.12
Exploration (first visit): +0.2
Total: +0.42 per step
```

**Scenario 2: Chasing (closing gap by 0.5m/step)**
```
Base: +0.1
Speed (at 80% max): +0.12
Proximity (at 10m): +0.1
Distance reduction: +0.25
Total: +0.57 per step
```

**Scenario 3: Close Pursuit (5m away, closing 1m/step)**
```
Base: +0.1
Speed (at 100% max): +0.15
Proximity (at 5m): +0.2
Distance reduction: +0.5
Total: +0.95 per step
```

**Scenario 4: Idle**
```
Base: +0.1
Idle penalty: -0.02
Total: +0.08 per step (still positive!)
```

**Scenario 5: Patrolling (revisit 1-3)**
```
Base: +0.1
Speed (at 80% max): +0.12
Revisit: 0.0 (no penalty)
Total: +0.22 per step
```

**Scenario 6: Excessive Camping (5th visit)**
```
Base: +0.1
Speed (at 80% max): +0.12
Revisit: -0.03
Total: +0.19 per step (still positive, just lower)
```

**Key Insights:**
- Minimum reward when idle: +0.08
- Typical exploring: +0.42
- Active pursuit: +0.57 to +0.95
- **All scenarios positive** - always incentivized to act

---

## New Hider Reward Structure

### Components

| Component | Value | Condition | Purpose |
|-----------|-------|-----------|---------|
| Survival | +0.1 | Alive during SEEK | Strong base incentive |
| Distance Bonus | 0 to +0.3 | Distance from seeker | Reward staying far |
| Escape Bonus | +0.3 per meter | Increasing distance | Strong reward for running |
| Approach Penalty | +0.2 per meter (negative) | Decreasing distance | Penalty for approaching danger |
| Speed Bonus | 0 to +0.08 | Moving > 0.1 m/s | Reward mobility |
| Exploration | +0.15 | First visit to cell | Find hiding spots |
| Revisit Penalty | 0 for 2 visits, then -0.01(n-1) | After 2nd visit | Allow repositioning |
| Idle Penalty | -0.02 | Speed < 0.1 m/s | Mild discourage idle |
| Caught Penalty | -50 | When caught | Strong sparse penalty |

### Net Hider Rewards

**Scenario 1: Exploring Far from Seekers (20m away)**
```
Survival: +0.1
Distance (20m / 30m max): +0.2
Speed (at 80% max): +0.064
Exploration (first visit): +0.15
Total: +0.514 per step
```

**Scenario 2: Escaping (distance increasing 0.5m/step)**
```
Survival: +0.1
Distance (15m / 30m max): +0.15
Escape bonus: +0.15
Speed (at 100% max): +0.08
Total: +0.48 per step
```

**Scenario 3: Hiding Close (5m away, stationary)**
```
Survival: +0.1
Distance (5m / 30m max): +0.05
Idle penalty: -0.02
Total: +0.13 per step (risky but possible)
```

**Scenario 4: Being Chased (distance decreasing 0.3m/step)**
```
Survival: +0.1
Distance (10m / 30m max): +0.1
Approach penalty: -0.06
Speed (at 100% max): +0.08
Total: +0.22 per step (still trying!)
```

**Scenario 5: Tactical Repositioning (2nd visit)**
```
Survival: +0.1
Distance (12m / 30m max): +0.12
Speed (at 80% max): +0.064
Revisit: 0.0 (no penalty)
Total: +0.284 per step
```

**Key Insights:**
- Minimum reward when hiding close: +0.13
- Typical exploring far: +0.51
- Active escaping: +0.48
- **All scenarios positive except when caught**

---

## Implementation Details

### Seeker Reward Computation

```python
# In hide_seek_supervisor.py compute_rewards() for seekers:

if self.phase == GamePhase.SEEK:
    # Base activity reward
    reward += 0.1
    
    # Speed rewards
    speed = self.compute_speed(seeker_pos, prev_pos, dt)
    if speed > 0.1:
        reward += (speed / MAX_VELOCITY) * 0.15
    else:
        reward += -0.02
    
    # Exploration rewards
    cell = self.get_grid_cell(seeker_pos)
    if cell not in visit_counts[i]:
        reward += 0.2  # First visit
        visit_counts[i][cell] = 1
    else:
        count = visit_counts[i][cell]
        if count < 3:
            reward += 0.0  # No penalty for patrolling
        else:
            reward += -0.01 * (count - 2)  # Mild penalty after 3rd
        visit_counts[i][cell] = count + 1
    
    # Distance-based rewards
    dist_to_hider = get_distance_to_nearest(seeker_pos, uncaught_hiders)
    if dist_to_hider != inf:
        # Proximity reward
        reward += max(0, (15.0 - dist_to_hider) / 15.0) * 0.3
        
        # Distance change reward
        if i in prev_distances:
            dist_reduction = prev_distances[i] - dist_to_hider
            if dist_reduction > 0:  # Closing in
                reward += 0.5 * dist_reduction
            else:  # Moving away
                reward += 0.1 * dist_reduction
```

### Hider Reward Computation

```python
# In hide_seek_supervisor.py compute_rewards() for hiders:

if self.phase == GamePhase.SEEK and not caught[i]:
    # Base survival
    reward += 0.1
    
    # Distance-based rewards
    dist_to_seeker = get_distance_to_nearest(hider_pos, seekers)
    if dist_to_seeker != inf:
        # Distance bonus
        reward += (dist_to_seeker / 30.0) * 0.3
        
        # Distance change reward
        if i in prev_distances:
            dist_change = dist_to_seeker - prev_distances[i]
            if dist_change > 0:  # Escaping
                reward += 0.3 * dist_change
            else:  # Approaching danger
                reward += 0.2 * dist_change
    
    # Speed rewards
    speed = self.compute_speed(hider_pos, prev_pos, dt)
    if speed > 0.1:
        reward += (speed / MAX_VELOCITY) * 0.08
    else:
        reward += -0.02
    
    # Exploration rewards
    cell = self.get_grid_cell(hider_pos)
    if cell not in visit_counts[i]:
        reward += 0.15  # First visit
        visit_counts[i][cell] = 1
    else:
        count = visit_counts[i][cell]
        if count < 2:
            reward += 0.0  # No penalty for repositioning
        else:
            reward += -0.01 * (count - 1)  # Mild penalty after 2nd
        visit_counts[i][cell] = count + 1
```

---

## Reward Magnitude Comparison

### Before vs After

| Metric | Seekers Before | Seekers After | Change |
|--------|---------------|---------------|---------|
| Base | 0.0 | +0.1 | +∞ |
| Speed Bonus | +0.02 | +0.15 | +650% |
| Exploration | +0.05 | +0.2 | +300% |
| Proximity | +0.1 | +0.3 | +200% |
| Distance Reduction | +0.2 | +0.5 | +150% |
| Time Penalty | -0.01 | 0.0 | Removed |
| Idle Penalty | -0.05 | -0.02 | -60% |
| Revisit Penalty | -0.02 | 0.0 to -0.01 | -50% to -100% |

| Metric | Hiders Before | Hiders After | Change |
|--------|--------------|--------------|---------|
| Survival | +0.05 | +0.1 | +100% |
| Distance | +0.1 | +0.3 | +200% |
| Escape | +0.1 | +0.3 | +200% |
| Speed | +0.02 | +0.08 | +300% |
| Exploration | +0.05 | +0.15 | +200% |
| Idle Penalty | -0.05 | -0.02 | -60% |
| Revisit Penalty | -0.02 | 0.0 to -0.01 | -50% to -100% |

**Summary:**
- Seekers: 2-6.5x stronger positive rewards
- Hiders: 2-3x stronger positive rewards
- Both: 50-100% weaker penalties

---

## Expected Behavioral Changes

### Seeker Behavior

**Before:**
- Minimal movement after initial exploration
- Often idle or wobbling in place
- Negative rewards after revisiting areas
- No incentive to actively search

**After:**
- Continuous active movement
- Systematic arena exploration
- Aggressive pursuit when hiders spotted
- Always positive rewards → always incentivized

**Emergent Strategies Expected:**
1. Sweeping search patterns
2. Speed-focused movement
3. Efficient pursuit trajectories
4. Coordinated team searching
5. Patrol-like behavior in key areas

### Hider Behavior

**Before:**
- Some exploration
- Tendency to stay in corners
- Moderate evasion
- Occasional camping

**After:**
- Active exploration for hiding spots
- Dynamic repositioning
- Strong evasion when spotted
- Balanced hiding vs mobility

**Emergent Strategies Expected:**
1. Distance maximization
2. Use of obstacles for cover
3. Predictive evasion
4. Tactical retreats
5. Corner-to-corner repositioning

---

## Configuration Updates

Updated `config/environment.yaml`:

```yaml
rewards:
  # HIDER ROLE: Focus on survival, evasion, and finding hiding spots
  hider:
    survive_full_episode: 50.0
    per_timestep_hidden: 0.1  # Doubled
    caught_penalty: -50.0
    distance_from_seeker_bonus: 0.3  # Tripled
    escape_bonus: 0.3  # NEW
    speed_bonus: 0.08  # Quadrupled
    exploration_bonus: 0.15  # Tripled
    idle_penalty: -0.02  # Reduced
    revisit_penalty_scale: 0.01  # Halved
    
  # SEEKER ROLE: Focus on active searching, chasing, and catching
  seeker:
    catch_hider: 100.0
    catch_all_hiders: 200.0
    base_activity_reward: 0.1  # NEW - replaces time penalty
    speed_bonus: 0.15  # 7.5x increase
    exploration_bonus: 0.2  # 4x increase
    proximity_bonus: 0.3  # Tripled
    distance_reduction_reward: 0.5  # 2.5x increase
    idle_penalty: -0.02  # Reduced
    revisit_penalty_scale: 0.01  # Halved
    revisit_tolerance: 3  # NEW - no penalty for first 3 visits
```

---

## Debugging & Monitoring

### Console Logging

Enhanced logging shows phase and min/avg/max rewards:

```
[Rewards] Phase=SEEK | Hiders: avg=0.487 min=0.130 max=0.642 | Seekers: avg=0.521 min=0.080 max=0.873
```

**Interpretation:**

- **Phase=SEEK**: Active gameplay phase
- **Hiders avg=0.487**: Healthy positive rewards
- **Seekers avg=0.521**: Strong positive rewards
- **All positive**: System working as intended

**Red Flags:**

- Seekers avg < 0.2: Not moving enough, check speed/exploration
- Hiders avg < 0.15: Too passive, check evasion
- Any negative averages: Problem with reward computation

### Testing Checklist

**Red Team (Seekers):**
- [ ] Moving continuously during SEEK phase
- [ ] Covering different areas of arena
- [ ] Pursuing blues when spotted
- [ ] Rewards between +0.3 and +1.0
- [ ] No prolonged idle behavior

**Blue Team (Hiders):**
- [ ] Exploring different areas
- [ ] Maintaining distance from reds
- [ ] Running when chased
- [ ] Rewards between +0.4 and +0.8
- [ ] Dynamic repositioning

**Console Validation:**
- [ ] Seeker rewards positive
- [ ] Hider rewards positive
- [ ] Phase transitions correctly
- [ ] Logging every ~1 second

---

## Integration with RL Training

### Learning Implications

**For PPO Algorithm:**

1. **Dense Rewards**: Every timestep has clear gradient
2. **Positive Signals**: Value function easier to learn (no sign ambiguity)
3. **Role Differentiation**: Agents learn distinct strategies
4. **Exploration**: High initial rewards encourage trying new actions
5. **Convergence**: Clear optima in both exploration and exploitation

**Expected Training Dynamics:**

```
Early Training (0-100k steps):
- Both teams explore randomly
- Positive rewards throughout
- Value function learns baseline ~0.5

Mid Training (100k-1M steps):
- Seekers learn systematic search
- Hiders learn evasion
- Strategies emerge organically
- Value estimates improve

Late Training (1M+ steps):
- Coordinated team play
- Sophisticated hide-and-seek
- High-level strategy
- Near-optimal policies
```

### Hyperparameter Recommendations

**If Seekers Too Aggressive:**
```yaml
base_activity_reward: 0.05  # Reduce from 0.1
speed_bonus: 0.1  # Reduce from 0.15
```

**If Seekers Too Passive:**
```yaml
base_activity_reward: 0.15  # Increase from 0.1
exploration_bonus: 0.3  # Increase from 0.2
```

**If Hiders Too Aggressive:**
```yaml
survival: 0.15  # Increase from 0.1
distance_bonus: 0.4  # Increase from 0.3
```

**If Hiders Too Passive:**
```yaml
speed_bonus: 0.12  # Increase from 0.08
exploration_bonus: 0.2  # Increase from 0.15
```

---

## Performance Impact

### Computational Overhead

**Per Timestep Per Agent:**
- Distance calculations: O(n) where n = opponent count
- Speed calculation: O(1)
- Grid cell lookup: O(1)
- Dictionary operations: O(1)

**Total:** ~50 operations per agent per step
**For 4 agents:** ~200 operations per step
**At 60 fps:** ~12,000 operations per second

**Impact:** Negligible (< 0.1% CPU)

### Memory Overhead

**Additional Memory:**
- Visit count dictionaries: ~3 KB worst case
- Previous positions/distances: ~80 bytes
- Speed calculations: ~32 bytes

**Total:** < 5 KB additional memory

---

## Files Modified

### 1. `RL_Drones/controllers/hide_seek_supervisor/hide_seek_supervisor.py`

**Hider Rewards (Lines 914-978):**
- Increased survival from 0.05 to 0.1
- Increased distance bonus from 0.1 to 0.3
- Increased escape bonus from 0.1 to 0.3
- Increased speed bonus from 0.02 to 0.08
- Increased exploration from 0.05 to 0.15
- Reduced idle penalty from -0.05 to -0.02
- Changed revisit penalty to 0 for first 2 visits
- Added comments explaining role-specific design

**Seeker Rewards (Lines 993-1064):**
- Added base activity reward of 0.1
- Increased speed bonus from 0.02 to 0.15
- Increased exploration from 0.05 to 0.2
- Changed revisit penalty to 0 for first 3 visits
- Increased proximity from 0.1 to 0.3
- Increased distance reduction from 0.2 to 0.5
- Removed time penalty
- Reduced idle penalty from -0.05 to -0.02
- Added comments explaining role-specific design

**Logging (Lines 1086-1106):**
- Added enhanced reward logging
- Shows phase name
- Shows min/avg/max for both teams
- Runs every 60 timesteps (~1 second)

**Lines Changed:** ~120 lines
**Net Addition:** ~30 lines

### 2. `config/environment.yaml`

**Rewards Section (Lines 55-90):**
- Complete redesign of reward parameters
- Added role-specific comments
- Updated all values to match implementation
- Documented purpose of each reward

**Lines Changed:** 35 lines

---

## Summary

✅ **Complete Role-Specific Reward System:**

1. **Seekers:** 2-6.5x stronger positive rewards for active pursuit
2. **Hiders:** 2-3x stronger positive rewards for survival & evasion
3. **Removed:** Time penalty, harsh revisit penalties, harsh idle penalties
4. **Added:** Base activity rewards, tolerance for patrolling/repositioning
5. **Result:** All active gameplay strongly positive, role-appropriate magnitudes

**Status:** Ready for testing in Webots. Red team should now move actively! 🎯

---

## Next Steps

1. **Test in Webots** - Verify both teams move actively
2. **Monitor Console** - Check reward values are in expected ranges
3. **Tune if Needed** - Adjust magnitudes based on observed behavior
4. **RL Training** - Deploy for full PPO training once validated
5. **Iterate** - Fine-tune based on emergent strategies

The system is now designed with the principle: **"Always reward good behavior strongly, penalize bad behavior mildly"**. This should result in much more dynamic and engaging hide-and-seek gameplay! 🚀

