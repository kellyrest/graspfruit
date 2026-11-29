# 命令行入口：解析参数 → 组装组件 → 执行单件或全量任务 → 输出结果并关闭环境。
# 具体的观察、定位、分割、抓放和验证流程由 ClosedLoopPipeline 执行。
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

from .artifacts import RunArtifacts
from .config import load_config
from .evaluation import evaluate_episode
from .grasping import CentroidGraspPlanner, GraspNetPlanner
from .models import PipelineState
from .pipeline import ClosedLoopPipeline
from .relations import INITIAL_SCENE_FRUIT_COUNTS
from .scene_graph import SceneGraphConfig
from .segmentation import BoxSegmenter, SAM2Segmenter
from .semantic import ClipSemanticConfig, build_semantic_guard
from .simulation import MujocoFruitEnv
from .sorting import SortAllCoordinator
from .verification import VisualVerifier
from .vlm import HeuristicVLM, OpenAICompatibleVLM


def parser() -> argparse.ArgumentParser:
    # 这里只定义参数；main() 中的 parse_args() 才实际读取命令行。
    result = argparse.ArgumentParser(description="Closed-loop VLM fruit sorting in MuJoCo")
    result.add_argument("--command", help="Chinese natural-language pick-and-place instruction")
    result.add_argument(
        "--sort-all",
        # 开关出现时设为 True，未传时为 False；headless、record 等开关同理。
        action="store_true",
        help="sort all nine fruit: apples to blue, bananas and pears to green",
    )
    # 同一种子用于初始化场景和规划器采样；配置路径会被转换为 Path 对象。
    result.add_argument("--seed", type=int, default=7)
    result.add_argument("--config", type=Path)
    # headless 关闭交互 Viewer，仍保留仿真与相机渲染；record 控制录像。
    result.add_argument("--headless", action="store_true")
    result.add_argument("--record", action="store_true")
    result.add_argument(
        "--mock-perception",
        action="store_true",
        help="explicit development mode without VLM, SAM2 or GraspNet; results are not experimental",
    )
    result.add_argument(
        "--grounding-mode",
        choices=("direct_bbox", "som_3d"),
        default=None,
        help="override grounding mode: direct_bbox (baseline) or som_3d (RGB-D 3D scene graph + SoM)",
    )
    result.add_argument(
        "--semantic-backend",
        choices=("hsv", "clip"),
        default=None,
        help="override pre-grasp semantic guard backend: hsv (baseline) or clip (OpenCLIP zero-shot)",
    )
    result.add_argument(
        "--grasp-mode",
        choices=("assist", "physics"),
        default=None,
        help="override MuJoCo grasping mode: assist (kinematic attach) or physics (pure friction contact + slip detection)",
    )
    result.add_argument(
        "--motion-planner",
        choices=("direct", "rrt_connect"),
        default=None,
        help="override motion planner: direct (cubic interpolation) or rrt_connect (3D collision-free RRT-Connect + minimum-jerk)",
    )
    return result


def build_pipeline(args: argparse.Namespace):
    # 默认 YAML → 可选用户 YAML → 下面的运行参数；指定环境变量再覆盖模型配置。
    # seed/headless/record 即使使用命令行默认值，也会覆盖 YAML 中的同名字段。
    overrides: dict[str, dict[str, object]] = {
        "runtime": {
            "seed": args.seed,
            "headless": args.headless,
            "record": args.record,
        }
    }
    if getattr(args, "grounding_mode", None) is not None:
        overrides["grounding"] = {"mode": args.grounding_mode}
    if getattr(args, "semantic_backend", None) is not None:
        overrides["semantic"] = {"backend": args.semantic_backend}
    sim_overrides: dict[str, object] = {}
    if getattr(args, "grasp_mode", None) is not None:
        sim_overrides["grasp_mode"] = args.grasp_mode
    if getattr(args, "motion_planner", None) is not None:
        sim_overrides["motion_planner"] = args.motion_planner
    if sim_overrides:
        overrides["simulation"] = sim_overrides
    config = load_config(args.config, overrides)
    # 全量模式自行生成逐件指令，与用户指定的单件指令互斥。
    if args.sort_all and args.command:
        raise SystemExit("--sort-all 与 --command 不能同时使用")
    # 普通模式优先使用 --command；未提供时等待终端输入，并去掉输入两端空白。
    command = "分拣桌面上的全部水果" if args.sort_all else args.command or input("请输入抓放指令：").strip()
    if not command:
        raise SystemExit("指令不能为空")
    # 创建本次运行目录，后续将图像、模型输出、事件日志和结果交给记录器保存。
    artifacts = RunArtifacts(config.runtime.run_root, command, args.seed, args.record)
    # 环境对象同时提供 RGB-D 观察、机械臂控制和仿真推进能力。
    # 交互模式下先延迟弹出 Viewer，待本地感知权重全部加载完再显示窗口，避免长时间静止等待。
    robot_kwargs: dict[str, object] = {"headless": config.runtime.headless}
    if "defer_viewer" in inspect.signature(MujocoFruitEnv).parameters:
        robot_kwargs["defer_viewer"] = not config.runtime.headless
    robot = MujocoFruitEnv(config.simulation, **robot_kwargs)
    try:
        # 按指定种子重置水果布局、机械臂状态等初始条件。
        robot.reset(args.seed)
        if args.record:
            # 传入保存帧的方法作为回调，由仿真环境按设定帧率调用。
            # 俯视流用于视觉决策，前向流用于展示，两者同步录制。
            robot.enable_recording(
                artifacts.motion_frame,
                fps=artifacts.video_fps,
                presentation_callback=artifacts.presentation_motion_frame,
            )
        if args.mock_perception:
            # 开发模式替换定位、分割和规划实现，仍使用 MuJoCo 环境执行抓放。
            print("WARNING: --mock-perception is development-only and is excluded from experiment metrics.")
            vlm = HeuristicVLM()
            segmenter = BoxSegmenter(config.sam)
            planner = CentroidGraspPlanner(robot)
        else:
            print("[INIT] Loading SAM 2.1, GraspNet and semantic guard...", flush=True)
            # VLM 通过兼容 OpenAI 的接口理解中文和图像，默认模型由配置指定。
            # “最近”关系需核对目标类和参考类实例数：单件初始场景每类有 3 件；
            # 全量模式桌面剩余数量不断变化，因此不强制符合初始数量。
            vlm = OpenAICompatibleVLM(
                config.vlm,
                expected_counts=None if args.sort_all else INITIAL_SCENE_FRUIT_COUNTS.copy(),
            )
            # SAM2 根据目标框分割像素；规划器结合 RGB-D 生成并筛选抓取位姿。
            segmenter = SAM2Segmenter(config.sam)
            planner = GraspNetPlanner(config.grasp, robot, seed=args.seed)

        semantic_guard = build_semantic_guard(
            config.semantic.backend,
            clip_config=ClipSemanticConfig(
                model_name=config.semantic.clip_model,
                pretrained=config.semantic.clip_pretrained,
                device=config.semantic.clip_device,
                min_probability=config.semantic.clip_min_probability,
                min_margin=config.semantic.clip_min_margin,
            ),
        )
        if hasattr(semantic_guard, "warmup"):
            semantic_guard.warmup()
        if not config.runtime.headless and hasattr(robot, "launch_viewer"):
            print("[INIT] Models ready; launching MuJoCo 3D viewer...", flush=True)
            robot.launch_viewer()
    except Exception:
        # reset、录像启用或模型构造失败时，main() 尚未拿到环境，在此关闭后再抛出。
        robot.close()
        raise

    scene_graph_config = SceneGraphConfig(
        height_above_table_m=config.grounding.height_above_table_m,
        min_cluster_pixels=config.grounding.min_cluster_pixels,
        cluster_radius_m=config.grounding.cluster_radius_m,
        refine_with_segmenter=config.grounding.refine_with_segmenter,
    )

    # 闭包复用外层已创建的模型和环境，为每件水果组装新的闭环流水线。
    # 全量模式传入各水果的记录器，命名前缀由 artifacts.scope() 提供；_prefix 当前未使用。
    def make_pipeline(run_artifacts, _prefix=""):
        return ClosedLoopPipeline(
            vlm=vlm,
            segmenter=segmenter,
            planner=planner,
            robot=robot,
            # 根据抓放前后的视觉证据检查动作是否成功。
            verifier=VisualVerifier(),
            artifacts=run_artifacts,
            max_attempts=config.runtime.max_attempts,
            # 单件自行收尾录像；全量模式由协调器在整批结束时统一收尾。
            finalize_artifacts=not args.sort_all,
            semantic_guard=semantic_guard,
            grounding_mode=config.grounding.mode,
            scene_graph_config=scene_graph_config,
        )

    # 单件直接创建流水线；全量协调器保存工厂函数，逐件创建流水线并共享场景。
    operation = (
        SortAllCoordinator(make_pipeline, artifacts) if args.sort_all else make_pipeline(artifacts)
    )
    # main() 用 command 执行单件任务，用 robot 管理环境生命周期。
    return command, robot, operation


def main(argv: list[str] | None = None) -> int:
    # argv=None 时读取进程命令行；调用者也可直接传入字符串列表。
    args = parser().parse_args(argv)
    # build_pipeline() 完整返回后才持有环境，供 finally 统一关闭。
    robot = None
    try:
        command, robot, operation = build_pipeline(args)
        before_gt = None
        eval_enabled = isinstance(operation, ClosedLoopPipeline) and hasattr(
            robot, "get_ground_truth_state"
        )
        if eval_enabled:
            before_gt = robot.get_ground_truth_state(include_masks=True)
        # 单件接收用户指令；全量协调器在内部生成各水果的指令。
        result = operation.run(command) if isinstance(operation, ClosedLoopPipeline) else operation.run()
        if eval_enabled and before_gt is not None:
            after_gt = robot.get_ground_truth_state(include_masks=False)
            run_dir = Path(result.run_directory) if result.run_directory else operation.artifacts.path
            eval_report = evaluate_episode(command, before_gt, after_gt, result, run_dir=run_dir)
            operation.artifacts.write_json("evaluation.json", eval_report)
        # 单件返回 Pydantic 结果对象，全量返回字典；统一转为可输出的 JSON 数据。
        payload = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        # 保留中文并缩进输出，方便在终端查看结果。
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        status = result.status if hasattr(result, "status") else result["status"]
        # 已返回任务结果：DONE 对应退出码 0，其余状态对应退出码 2。
        return 0 if status == PipelineState.DONE else 2
    except (RuntimeError, FileNotFoundError) as exc:
        # 入口捕获到这两类错误时，向标准错误输出诊断提示并返回退出码 3。
        print(f"Environment error: {exc}", file=sys.stderr)
        print("Run: python -m graspfruit.env_check --strict", file=sys.stderr)
        return 3
    finally:
        # 组装成功后，任务正常返回或抛出异常都会走到这里，释放渲染器和 Viewer。
        if robot is not None:
            robot.close()


# python -m graspfruit.demo 从这里进入；作为模块导入时不会自动执行任务。
if __name__ == "__main__":
    # 将 main() 返回的整数交给操作系统作为进程退出码。
    raise SystemExit(main())
