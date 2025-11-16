#!/usr/bin/env python3
"""
Quick test script to verify Webots connection and spawn visible agents.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from environment.hide_seek_env import HideSeekEnv

def main():
    print("=" * 80)
    print("WEBOTS CONNECTION TEST")
    print("=" * 80)
    
    # Create environment with real Webots (not mock)
    print("\n1. Creating environment (connecting to Webots)...")
    env = HideSeekEnv(
        config_path='config/environment.yaml',
        team_size=2,
        use_mock=False  # Use REAL Webots
    )
    
    print("✓ Environment created")
    
    # Reset to spawn agents
    print("\n2. Resetting environment (spawning agents)...")
    obs, info = env.reset()
    
    print("✓ Agents spawned!")
    print(f"  - Observation keys: {obs.keys()}")
    if 'hiders' in obs:
        print(f"  - Number of hiders: {len(obs['hiders'])}")
    if 'seekers' in obs:
        print(f"  - Number of seekers: {len(obs['seekers'])}")
    
    # Run for a few steps to test
    print("\n3. Running simulation for 100 steps...")
    for i in range(100):
        # Random actions
        actions = {
            'hiders': [{'velocity': [0, 0, 0]} for _ in range(2)],
            'seekers': [{'velocity': [0, 0, 0]} for _ in range(2)]
        }
        
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        if (i + 1) % 20 == 0:
            print(f"  Step {i + 1}/100")
        
        if terminated or truncated:
            print(f"  Episode ended at step {i + 1}")
            obs, info = env.reset()
            print("  Environment reset")
        
        time.sleep(0.01)  # Small delay to see agents
    
    print("\n✓ Test complete!")
    print("\nYou should see:")
    print("  - 2 BLUE drones (hiders) on the left side")
    print("  - 2 RED drones (seekers) on the right side")
    print("  - Movable boxes and ramps in the center")
    
    # Keep running to observe
    print("\n4. Keeping simulation running for 30 seconds...")
    print("   (Press Ctrl+C to stop)")
    
    try:
        for _ in range(3000):  # 30 seconds at 100Hz
            actions = {
                'hiders': [{'velocity': [0, 0, 0]} for _ in range(2)],
                'seekers': [{'velocity': [0, 0, 0]} for _ in range(2)]
            }
            env.step(actions)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n\nStopping...")
    
    env.close()
    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)

if __name__ == '__main__':
    main()

