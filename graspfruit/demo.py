from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import RunArtifacts
from .config import load_config
from .grasping import CentroidGraspPlanner, GraspNetPlanner
from .models import PipelineState
from .pipeline import ClosedLoopPipeline
from .segmentation import BoxSegmenter, SAM2Segmenter
from .simulation import MujocoFruitEnv
from .verification import VisualVerifier
from .vlm import HeuristicVLM, OpenAICompatibleVLM


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Closed-loop VLM fruit sorting in MuJoCo")
    result.add_argument("--command", help="Chinese natural-language pick-and-place instruction")
    result.add_argument("--seed", type=int, default=7)
    result.add_argument("--config", type=Path)
    result.add_argument("--headless", action="store_true")
    result.add_argument("--record", action="store_true")
    result.add_argument(
        "--mock-perception",
        action="store_true",
        help="explicit development mode without VLM, SAM2 or GraspNet; results are not experimental",
    )
    return result


def build_pipeline(args: argparse.Namespace):
    config = load_config(
        args.config,
        {
            "runtime": {
                "seed": args.seed,
                "headless": args.headless,
                "record": args.record,
            }
        },
    )
    command = args.command or input("请输入抓放指令：").strip()
    if not command:
        raise SystemExit("指令不能为空")
    artifacts = RunArtifacts(config.runtime.run_root, command, args.seed, args.record)
    robot = MujocoFruitEnv(config.simulation, headless=config.runtime.headless)
    try:
        robot.reset(args.seed)
        if args.record:
            robot.enable_recording(artifacts.motion_frame, fps=artifacts.video_fps)
        if args.mock_perception:
            print("WARNING: --mock-perception is development-only and is excluded from experiment metrics.")
            vlm = HeuristicVLM()
            segmenter = BoxSegmenter(config.sam)
            planner = CentroidGraspPlanner(robot)
        else:
            vlm = OpenAICompatibleVLM(config.vlm)
            segmenter = SAM2Segmenter(config.sam)
            planner = GraspNetPlanner(config.grasp, robot, seed=args.seed)
    except Exception:
        robot.close()
        raise
    return command, robot, ClosedLoopPipeline(
        vlm=vlm,
        segmenter=segmenter,
        planner=planner,
        robot=robot,
        verifier=VisualVerifier(),
        artifacts=artifacts,
        max_attempts=config.runtime.max_attempts,
    )


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    robot = None
    try:
        command, robot, pipeline = build_pipeline(args)
        result = pipeline.run(command)
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0 if result.status == PipelineState.DONE else 2
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"Environment error: {exc}", file=sys.stderr)
        print("Run: python -m graspfruit.env_check --strict", file=sys.stderr)
        return 3
    finally:
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    raise SystemExit(main())
