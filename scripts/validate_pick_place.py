"""Deterministic robot-first acceptance test, independent of VLM/SAM/GraspNet.

Run this before the full demo to prove the official UR5e, physical Robotiq
contacts, scanned fruit and both bins work as a pick-and-place system.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from graspfruit.config import SimulationConfig
from graspfruit.models import BinName, GraspCandidate
from graspfruit.simulation import MujocoFruitEnv

CASES = (
    (1, "apple", BinName.BLUE),
    (3, "banana", BinName.GREEN),
    (8, "pear", BinName.GREEN),
)
GRASPNET_TOP_DOWN = np.asarray(
    [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]
)


def inside_bin(position: np.ndarray, destination: BinName) -> bool:
    center = {
        BinName.BLUE: (0.27, -0.50),
        BinName.GREEN: (0.27, 0.50),
    }[destination]
    return abs(position[0] - center[0]) < 0.12 and abs(position[1] - center[1]) < 0.10


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate official robot pick and place")
    parser.add_argument("--viewer", action="store_true", help="show the MuJoCo viewer")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    results = []
    for fruit_index, kind, destination in CASES:
        env = MujocoFruitEnv(
            SimulationConfig(settle_steps=300, control_steps=260),
            headless=not args.viewer,
        )
        try:
            env.reset(args.seed)
            body_id = env.fruit_ids[fruit_index]
            pose = np.eye(4)
            pose[:3, :3] = GRASPNET_TOP_DOWN
            pose[:3, 3] = env.data.xpos[body_id]
            pose[2, 3] += 0.003
            candidate = GraspCandidate(
                pose_camera=pose.copy(),
                pose_world=pose,
                width=0.07,
                score=1.0,
                source_index=0,
                filters_passed=["deterministic_robot_acceptance_test"],
            )
            env.execute_pick(candidate)
            env.execute_place(destination)
            final_position = env.data.xpos[body_id].copy()
            passed = bool(inside_bin(final_position, destination))
            results.append(
                {
                    "fruit": kind,
                    "destination": destination.value,
                    "final_position": final_position.tolist(),
                    "passed": passed,
                }
            )
        finally:
            env.close()
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
