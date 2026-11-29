# demo.py：从启动参数到一次抓放任务

状态：已展开。源码核对日期：2026-11-13。基线为 HEAD `01ac0ca` 加当前工作区未提交改动，以当前源码为准。

本讲义只覆盖 `graspfruit/demo.py` 的启动、装配、分支、返回和清理。根目录已有 `tutorial.md` 七天学习计划，本文件单独保存本次文件讲解，保留原课程与笔记。

## 场景与主链

以 `python -m graspfruit.demo --command "把离香蕉最近的苹果放进蓝色篮子" --seed 7 --record` 为例：入口读取参数，创建记录器、仿真环境和模型，再执行单件任务，输出结果并关闭环境。

```text
模块启动（demo.py:122）
  → main()（103）
  → parser().parse_args(argv)（104）
  → build_pipeline(args)（107）
      → 配置、指令、记录器、仿真环境、模型
      → make_pipeline() 创建单件流水线
      → 全量模式改为创建 SortAllCoordinator
  → operation.run(...)（108）
  → JSON 输出、退出码、关闭环境
```

阅读顺序：先看 `demo.py` 的模块入口、`main()`、`parser()`、`build_pipeline()`；再按需查看 `config.py:73` 的配置合并、`pipeline.py:24` 的闭环和 `sorting.py:27` 的全量循环。模型内部算法与机械臂控制留到对应文件阅读。

## 1. 模块入口：第 122 行

```python
if __name__ == "__main__":
    raise SystemExit(main())
```

使用 `python -m graspfruit.demo` 启动时，本模块的 `__name__` 为 `"__main__"`，执行 `main()`，再把返回的整数作为进程退出码。其他模块导入它时，这两行不会启动任务。文件顶部的 `.config` 等是包内相对导入，适合从项目根目录使用 `-m` 启动。

`pyproject.toml:28` 也将安装后的 `graspfruit` 命令映射到同一个 `main()`。

## 2. main() 解析参数：第 103、21 行

`parser()` 创建参数解析器；`parse_args(argv)` 才实际解析参数，得到 `argparse.Namespace`。例如 `--seed 7` 对应 `args.seed == 7`，`--sort-all` 对应 `args.sort_all == True`。

| 参数 | 作用 | 未传时 |
|---|---|---|
| `--command` | 单件抓放中文指令 | `None`，普通模式随后要求终端输入 |
| `--sort-all` | 分拣全部 9 件水果 | `False` |
| `--seed` | 场景随机初始化与规划器采样的种子 | `7` |
| `--config` | 自定义 YAML 路径，转换为 `Path` | `None` |
| `--headless` | 关闭交互 Viewer，继续仿真和图像渲染 | `False` |
| `--record` | 启用录像 | `False` |
| `--mock-perception` | 使用启发式定位、框分割和简化规划 | `False` |

`action="store_true"` 表示出现该开关就设为 `True`。`argv=None` 时读取进程命令行，也可以通过 `main(["--sort-all", "--headless"])` 显式传入参数列表。

## 3. build_pipeline() 读取配置和指令：第 41 行

`load_config(args.config, overrides)` 先读 `graspfruit/configs/default.yaml`，合并可选的自定义 YAML，再合并入口传入的运行参数；VLM 等指定配置还会从环境变量读取覆盖值。

入口总会传入 `seed`、`headless`、`record`。因此，即使没有显式写这三个命令行参数，解析器的默认值也会覆盖 YAML 中对应字段。`max_attempts` 等字段仍由配置提供，当前默认最大尝试次数为 5。

第 52 行拒绝同时使用 `--sort-all` 与 `--command`。第 54 行的指令选择可展开为：

```python
if args.sort_all:
    command = "分拣桌面上的全部水果"
elif args.command:
    command = args.command
else:
    command = input("请输入抓放指令：").strip()
```

随后用 `if not command` 拒绝空字符串。这里的 `.strip()` 只作用于交互输入。

## 4. 创建记录器、环境和录像回调：第 57 行

`RunArtifacts(...)` 创建本次运行目录，并先写入 `run.json`，后续接收图像、掩码、候选、日志与结果。记录器默认根目录为 `runs/`。

`MujocoFruitEnv(...)` 创建仿真环境对象；`robot.reset(args.seed)` 按指定种子重置场景。变量 `robot` 同时承担场景观察和机器人执行接口。

启用 `--record` 时，`robot.enable_recording()` 接收两个方法作为回调：`artifacts.motion_frame` 写入俯视动作画面，`artifacts.presentation_motion_frame` 写入前向展示画面。这里传入方法对象，仿真运行时再调用它们保存帧。前向展示画面用于观看，视觉决策使用俯视图。

## 5. 选择模型实现：第 67 行

| 职责 | 正式模式 | `--mock-perception` 模式 |
|---|---|---|
| 按中文与图像定位目标 | `OpenAICompatibleVLM` | `HeuristicVLM` |
| 生成目标掩码 | `SAM2Segmenter` | `BoxSegmenter` |
| 生成抓取候选 | `GraspNetPlanner` | `CentroidGraspPlanner` |

VLM 默认配置选择 Qwen3-VL，服务地址、模型名和密钥取决于配置及环境变量；SAM2 与 GraspNet 在本机运行。此处构造组件，实际目标定位、分割和规划由流水线调用。

mock 模式仍使用 MuJoCo 仿真、机器人执行和 `VisualVerifier`；它跳过三个正式感知/规划实现，流水线结果会标记 `mock_mode`。

`expected_counts=None if args.sort_all else INITIAL_SCENE_FRUIT_COUNTS.copy()` 控制最近关系的实例数量校验：单件任务从完整场景开始，相关类别应各有 3 件；全量任务的桌面剩余数量不断减少，因此不固定要求初始数量。该设置不直接代替视觉目标定位。

## 6. make_pipeline() 组装任务：第 85 行

内部函数返回 `ClosedLoopPipeline(...)`，把外层已经创建的 `vlm`、`segmenter`、`planner`、`robot` 与新的 `VisualVerifier()`、传入的记录器组合起来。这种将组件对象交给流水线的方式叫依赖注入。

内部函数引用外层变量形成闭包。全量协调器保存这个工厂函数，每件水果调用一次，创建新流水线；它们复用同一批模型和同一个仿真场景。每次 `run()` 的目标决策、重试次数等局部状态重新开始。`run_artifacts` 可以替换成带该水果前缀的记录器，具体见 `sorting.py:41` 与 `artifacts.py:139`。

`_prefix` 参数当前没有在函数体内使用；实际证据命名前缀由 `artifacts.scope(prefix)` 提供。

`finalize_artifacts=not args.sort_all` 决定录像何时收尾：单件流水线在自己的 `finally` 中调用 `finalize()`；全量分拣在协调器结束时统一调用，保证连续录制。结果 JSON 和日志仍在执行过程中保存。

第 97 行根据 `args.sort_all` 选择返回的 `operation`：普通模式是 `ClosedLoopPipeline`，全量模式是 `SortAllCoordinator`。最后返回 `(command, robot, operation)` 给 `main()`。

## 7. 执行、输出和清理：第 108 行

```python
result = operation.run(command) if isinstance(operation, ClosedLoopPipeline) else operation.run()
```

单件流水线接收中文指令，执行观察、定位、分割、规划、抓取、验抓、放置、验放。全量协调器自行生成每件水果的指令，按苹果进蓝框、香蕉和梨进绿框的顺序执行 9 件；任一件返回失败即结束。

单件返回 Pydantic `ExecutionResult`，通过 `model_dump(mode="json")` 转为可序列化的字典；全量模式已经返回字典。`json.dumps(..., ensure_ascii=False, indent=2)` 让终端输出保留中文并缩进。

| 本段返回码 | 条件 |
|---|---|
| `0` | 任务状态为 `DONE` |
| `2` | 已返回任务结果，但状态不是 `DONE` |
| `3` | `main()` 捕获到 `RuntimeError` 或 `FileNotFoundError` |

返回码 3 时向标准错误输出提示，并建议运行环境检查。命令行解析失败和主动 `SystemExit` 由各自路径退出，不经过这张表中的任务结果分支。

初始化中的 `try/except Exception` 覆盖 `reset()`、录像启用与模型构造，异常时关闭局部环境再向外抛出。`build_pipeline()` 完整返回后，`main()` 的 `finally` 负责关闭环境，覆盖任务运行与结果输出的成功或异常。`MujocoFruitEnv(...)` 构造本身和第 85 行之后的组装不在前一个 `try` 的覆盖范围内。

## 用示例串起流程

示例命令解析出中文指令、种子 7、录像开启；入口合并配置、创建运行目录、重置场景、注册录像回调，创建正式模型和单件流水线。`main()` 调用 `run(command)`，流水线完成闭环并返回结果，入口输出 JSON、计算退出码，关闭环境，模块入口把整数交给操作系统。

将示例换成 `--sort-all --seed 7 --record` 时，入口创建全量协调器。协调器为每件水果生成指令并创建新流水线；模型和场景持续共享，最终统一收尾录像并返回全量摘要。

自行复述：如果带着 `--sort-all --record` 启动，为什么 `make_pipeline()` 会被调用多次，而 `MujocoFruitEnv` 的创建和正式模型构造只执行一次？请沿 `demo.py:85` → `sorting.py:41` → `pipeline.py:24` 说明。
