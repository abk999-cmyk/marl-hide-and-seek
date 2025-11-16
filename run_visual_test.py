#!/usr/bin/env python3
"""
Visual test script with clear instructions.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from environment.hide_seek_env import HideSeekEnv

print("=" * 80)
print("HIDE AND SEEK RL - VISUAL TEST")
print("=" * 80)
print()
print("📋 INSTRUCTIONS:")
print("1. Look at the Webots window")
print("2. Click the PLAY button (▶️) in the top toolbar")
print("3. Wait for 'Socket server started' message in Webots console")
print("4. Come back here and press ENTER")
print()
input("Press ENTER when Webots simulation is running... ")

print("\n🔌 Connecting to Webots...")
print("This may take a few seconds...\n")

try:
    env = HideSeekEnv(
        config_path='config/environment.yaml',
        team_size=2,
        use_mock=False  # Use REAL Webots
    )
    print("✓ Connected!")
    
    print("\n🎬 Spawning agents...")
    obs, info = env.reset()
    
    num_hiders = len(obs.get('hiders', []))
    num_seekers = len(obs.get('seekers', []))
    
    print(f"✓ Spawned {num_hiders} hiders and {num_seekers} seekers")
    
    if num_hiders == 0 and num_seekers == 0:
        print("\n⚠️  WARNING: No agents spawned!")
        print("Check the Webots console for error messages")
        sys.exit(1)
    
    print("\n🎮 Running simulation...")
    print("=" * 80)
    print("LOOK AT WEBOTS WINDOW:")
    print("  🔵 BLUE SPHERES = Hiders (moving right)")
    print("  🔴 RED SPHERES = Seekers (moving left)")  
    print("  📦 BROWN BOXES = Obstacles")
    print("  ⬜ GRAY BLOCKS = Ramps")
    print("=" * 80)
    print("\nRunning for 60 seconds... (Press Ctrl+C to stop)\n")
    
    for i in range(6000):  # 60 seconds
        actions = {
            'hiders': [{'velocity': [0.2, 0, 0]} for _ in range(num_hiders)],
            'seekers': [{'velocity': [-0.2, 0, 0]} for _ in range(num_seekers)]
        }
        
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        if (i + 1) % 100 == 0:
            progress = (i + 1) / 60
            print(f"  {progress:.1f} seconds elapsed...")
        
        if terminated or truncated:
            print(f"\n  Episode ended at {(i+1)/100:.1f} seconds")
            print("  Resetting...")
            obs, info = env.reset()
        
        time.sleep(0.01)
    
    print("\n✅ Test complete!")
    env.close()
    
except KeyboardInterrupt:
    print("\n\n⏹️  Stopped by user")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    try:
        env.close()
    except:
        pass

print("\n" + "=" * 80)
print("To run full training, use:")
print("  python train.py --episodes 1000 --team-size 2")
print("=" * 80)

