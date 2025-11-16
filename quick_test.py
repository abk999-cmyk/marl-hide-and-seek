#!/usr/bin/env python3
"""Super simple test - just spawn agents and keep them visible."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from environment.hide_seek_env import HideSeekEnv

print("Creating environment...")
env = HideSeekEnv(config_path='config/environment.yaml', team_size=2, use_mock=False)

print("Resetting (spawning agents)...")
obs, info = env.reset()

print(f"Hiders: {len(obs.get('hiders', []))}")
print(f"Seekers: {len(obs.get('seekers', []))}")

print("\nKeeping simulation running for 60 seconds...")
print("Look at Webots window for BLUE (hiders) and RED (seekers) drones!")

try:
    for i in range(6000):  # 60 seconds
        actions = {
            'hiders': [{'velocity': [0.1, 0, 0]} for _ in range(2)],
            'seekers': [{'velocity': [-0.1, 0, 0]} for _ in range(2)]
        }
        env.step(actions)
        if i % 100 == 0:
            print(f"Step {i}/6000")
        time.sleep(0.01)
except KeyboardInterrupt:
    print("\nStopped")

env.close()
print("Done!")

