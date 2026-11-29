# GraspFruit

面向原生 Windows 的闭环水果抓取实验：自然语言关系指令由 VLM 定位目标，SAM 2.1
生成实例掩码，GraspNet 预测 6D 抓取，MuJoCo 中的 UR5e + Robotiq 2F-85 完成抓放，
最后通过视觉证据验证抓取和入篮结果。

完整数据流、代码阅读顺序、抓放控制、验证与重试说明见
[GraspFruit 全流程阅读指南](docs/WORKFLOW_GUIDE.md)。

> 当前场景包含 3 个苹果、3 根香蕉、3 只青绿色鸭梨，以及蓝、绿两个果篮。
> 固定映射为苹果→蓝框，香蕉和鸭梨→绿框。MuJoCo 真值只用于测试与
> episode 结束后的评分，不参与运行时决策。

## Demo

### v0.1 · 单件抓放

| Apple → blue bin | Banana → green bin |
|:---:|:---:|
| [![Apple demo](docs/media/apple_to_blue_bin.gif)](docs/media/apple_to_blue_bin.mp4) | [![Banana demo](docs/media/banana_to_green_bin.gif)](docs/media/banana_to_green_bin.mp4) |
| [`30 FPS MP4`](docs/media/apple_to_blue_bin.mp4) | [`30 FPS MP4`](docs/media/banana_to_green_bin.mp4) |

GIF 为约 1.5× 加速预览；MP4 保留真实仿真时长。两个演示均使用 VLM API + SAM2 +
GraspNet，不是 mock perception。

### v0.2 · 9 件水果全量分拣

| 俯视决策视角 | 前向展示视角 |
|:---:|:---:|
| [![v0.2 overhead sort-all demo](docs/media/v0.2_sort_all_overhead_2x.gif)](docs/media/v0.2_sort_all_overhead_2x.mp4) | [![v0.2 front sort-all demo](docs/media/v0.2_sort_all_front_2x.gif)](docs/media/v0.2_sort_all_front_2x.mp4) |
| [`2× MP4`](docs/media/v0.2_sort_all_overhead_2x.mp4) | [`2× MP4`](docs/media/v0.2_sort_all_front_2x.mp4) |

v0.2 在同一场景中完成 9/9 全量分拣：3 个苹果进入蓝框，3 根香蕉和 3 只青绿色
鸭梨进入绿框。俯视画面是 Qwen3-VL、SAM2 和抓取规划使用的视觉信号；前向画面仅同步
录制用于展示。两列演示均为 2× 加速，完整闭环仍逐件执行观察、抓放和视觉验证。

## Pipeline

```text
OBSERVE → GROUND → SEGMENT → PLAN_GRASP → PICK → VERIFY_PICK
        → PLACE → VERIFY_PLACE → DONE / RETRY / FAILED
```

- **Ground**：OpenAI-compatible 多模态 API 输出经 Pydantic 校验的目标框和果篮；
  “离某类水果最近的另一类水果”额外列出相关实例，由程序重新计算图像距离并选目标。
- **Segment**：SAM 2.1 base+ 接收框提示，按质量、框覆盖率和有效深度选掩码。
- **抓前类别复核**：独立解析受支持指令中的目标类别、参照类别和目标篮；定位字段必须
  与任务一致。分割后用掩码内颜色与粗形状复核当前固定场景的红苹果、黄香蕉、黄绿梨，
  仅 `PASS` 能进入规划。`CONFLICT` 或 `UNKNOWN` 清空旧定位，在现有次数限制内重新观察、
  定位；达到上限记失败，拒绝发生在运动前时不发送额外归位命令。
- **Plan**：目标掩码点云进入 GraspNet；候选依次经过碰撞、NMS、宽度、接近方向和
  预抓取、抓取、抬升三个关键姿态的 IK 可达性检查。
- **Execute**：官方 UR5e/2F-85 模型执行预抓取、下降、闭合、抬升、入篮、释放、撤离；
  回位从实际关节状态平滑开始，位置、速度与短时位置变化均满足阈值后才结束，超时记失败。
- **Verify**：图像运动验证抓取，果篮区域深度变化验证放置；可重试错误最多尝试五次，
  回位失败终止本次任务。

最近关系当前支持“离<水果类别>最近的<水果类别>”句型，以俯视图中实例框中心的像素
距离为准，对每个目标比较所有已检测的参照实例。实例缺整类、重复、置信度不足或
最近距离近似并列时拒绝执行。距离、实例清单和实际选择写入 `grounding_relation.json`，
回位验收指标写入成功结果的 `metrics.safe_return`。额外的属性、否定和多任务指令会
在调用模型前拒绝；单件入口重置后的固定场景要求相关类别的清单数量各为3，数量不符
先请求修复，仍不符则停止。全量分拣使用动态剩余实例清单。类别和框的准确性仍需图像复核。

抓前复核支持当前 batch 的三条指令、README 的“香蕉左边较小的苹果”、简单类别与
最左/最右/较小/最小选择，以及全量协调器生成的固定模板。未知语法、额外否定、多目标
或路线冲突在首次观察和 VLM 请求前拒绝。任务解析只提取约束，不验证左右、大小或最近
关系是否真的选对同类实例。

颜色复核是当前固定纹理场景的保守规则，HSV 颜色比例不是准确率或模型概率；灰暗、
混色、像素证据不足、背景过多或形状不支持时返回 `UNKNOWN`。它不替代掩码质量检查、
同类实例关联或放后身份验收。审计证据保存为 `task.json`、`attempt_N_semantic.json`
以及 `result.metrics.semantic_guard`；其 `scope=class_consistency_only`。

## 已验证环境

- Windows 11 x64
- Python 3.11
- PyTorch `2.10.0+cu128` / torchvision `0.25.0+cu128`
- CUDA Toolkit 12.8
- Visual Studio 2022 v143 / MSVC 14.39
- RTX 5060 Laptop GPU (`sm_120`)
- MuJoCo 3.11.0

其他 CUDA/PyTorch 组合可能可用，但未在本仓库验证。

## 安装

### 1. 创建环境

```powershell
conda env create -f environment-windows.yml
conda activate graspfruit
python -m pip install torch==2.10.0 torchvision==0.25.0 `
  --index-url https://download.pytorch.org/whl/cu128
```

### 2. 编译 Windows 依赖

从 **x64 Native Tools Command Prompt for VS 2022** 进入仓库，再运行：

```cmd
call C:\Users\<YOU>\anaconda3\Scripts\activate.bat graspfruit
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

脚本会获取固定版本的 SAM2、GraspNet baseline 和 GraspNetAPI，并应用 Windows/MSVC
兼容补丁。`third_party/` 不提交到仓库。

### 3. 放置权重

GraspNet 权重不随仓库发布。接受其官方非商业研究许可后，将文件放到：

```text
checkpoints/graspnet/checkpoint-rs.tar
```

也可使用：

```powershell
powershell scripts\download_models.ps1 -CheckpointUrl "<official-direct-url>"
```

SAM2 权重在首次加载时由 Hugging Face 下载并缓存。

### 4. 配置 VLM API

API Key 只从环境变量读取，不要写入 YAML 或提交到 Git：

```powershell
$env:GRASPFRUIT_VLM_API_KEY = "sk-..."
$env:GRASPFRUIT_VLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:GRASPFRUIT_VLM_MODEL = "qwen3-vl-plus"
```

如需持久保存，可使用 Windows 用户环境变量；重启终端后才会生效。

### 5. 环境检查

```powershell
python -m graspfruit.env_check --strict
python scripts\validate_pick_place.py
python -m pytest -q
```

`validate_pick_place.py` 不调用 VLM/SAM/GraspNet，只验证机器人、真实网格、夹爪接触和
两个果篮；完整模型运行前应先通过这一硬闸门。

## 运行

全量分拣 9 个水果（功能 1）：

```powershell
python -m graspfruit.demo --sort-all --seed 7 --record
```

全量模式会对每件水果重新执行观察、定位、分割、抓取规划、抓放和视觉验证；任一件未验证即停止，
最终结果写入 `sort_result.json`。项目级 Agent 操作约束见
`.agents/skills/graspfruit-sort-all/SKILL.md`。

单件自然语言抓放：

```powershell
python -m graspfruit.demo `
  --command "把香蕉左边较小的苹果放进蓝色篮子" `
  --seed 7 `
  --record
```

不传 `--command` 时进入终端交互。`--headless` 关闭 Viewer。`--record` 会生成：

- `replay.mp4`：按仿真时间采样的连续 30 FPS 动作；
- `presentation_replay.mp4`：与俯视流同步的前向展示视角，仅用于观看，不参与视觉决策；
- `summary.mp4`：抓前、掩码、抓后和放后等关键帧摘要；
- RGB-D、VLM 原始/解析输出、SAM 掩码、候选、事件日志和 `result.json`。
- `task.json` 与 `attempt_N_semantic.json`：独立任务约束和每轮抓前类别复核证据。

运行产物写入 `runs/`，该目录默认不纳入 Git。

## 关键代码

```text
graspfruit/
├── pipeline.py          # 闭环状态机、安全边界和重试
├── vlm.py               # OpenAI-compatible VLM + JSON schema
├── segmentation.py      # SAM2 框提示和稀疏关键帧跟踪
├── task.py              # 受支持指令的独立任务约束解析
├── semantic.py          # 固定场景的抓前类别相容性门槛
├── grasping.py          # 点云、GraspNet 推理和候选过滤
├── simulation.py        # UR5e/2F-85、IK、执行和连续录制
├── scene_builder.py     # 明亮场景、YCB 水果和果篮
└── verification.py      # 抓取/放置视觉验证
```

开发期可用 `--mock-perception` 跳过重模型，但结果会明确标记为 mock，不能计入正式实验。
固定种子批处理见 `python -m graspfruit.batch --seeds 24`。

批处理为每批生成唯一 batch ID，并通过每个子进程独立的 `--config` 设置
`runtime.run_root`。证据保存在汇总文件同级的
`batches/<batch_id>/episode_<seed>/`，包括配置、`stdout.log`、`stderr.log` 和该单件的运行目录。
收集器只读取本单件目录，核对 `run.json` 的 seed/command、结果的 command/目录和退出码：
`DONE` 必须对应退出码 0，`FAILED` 必须对应 2。没有结果记 `NO_RESULT`；多份、损坏或身份不符记
`DATA_ERROR`，均保留在计划运行数的分母中。

汇总中的 `successes` 只计通过校验且明确 `mock_mode=false` 的 `DONE`；
`runner_successes` 还包含通过校验的 mock 或模式未知 `DONE`，仅用于诊断。
`valid_results`、`no_results`、`data_errors`、`failed_results` 等字段分别记录有效、缺失、
数据错误和最终失败数量。每条结果保留日志路径；重试次数来自本次 `events.jsonl` 的 `RETRY`
事件，日志不可用时保持未知。

`accepted` 要求全部结果有效且明确为非 mock、至少 24 次计划运行、正式 `DONE` 比例不低于
80%；`acceptance_scope=runner_status_only` 表明这只是运行器验收。小样本即使全部 `DONE`，
批处理仍返回退出码 2，表示尚未达到该门槛。`semantic_review` 初始为 `PENDING`，
正确目标是否实际入篮需另行对照图像复核，不能把上述比例当作语义正确率。

## Windows 踩坑

1. **PowerShell 不能使用 `call`**：`call activate.bat` 是 CMD 语法。在 PowerShell 用
   `conda activate graspfruit`；或直接从 x64 VS Developer CMD 执行安装。
2. **`cl.exe not found`**：普通终端没有 MSVC 环境。必须打开 x64 VS Developer shell，
   并确认 `cl` 显示 19.39.x。
3. **PyTorch wheel 不等于 CUDA Toolkit**：wheel 可运行 CUDA，但编译 PointNet++ 仍需
   `nvcc --version` 可用。扩展成功后，普通推理终端不需要一直把 `cl/nvcc` 放在 PATH。
4. **RTX 50 系列**：构建前设置 `TORCH_CUDA_ARCH_LIST=12.0`。安装脚本已经代设。
5. **不要安装旧 k-NN 扩展**：在线推理只需 PointNet++；旧 k-NN 是标签生成路径，容易在
   新 PyTorch/Windows 上失败。
6. **GraspNet 坐标约定**：GraspNet local X 是接近轴，官方 Robotiq `pinch` TCP 的 local Z
   是接近轴。直接把旋转矩阵交给 IK 会造成腕部错误姿态，本项目在机器人适配层转换。
7. **规划时机械臂乱动**：不要在 Viewer 使用的 `MjData` 上迭代 IK。本项目使用独立规划
   状态，规划为空时严格不发机器人命令。
8. **视频像幻灯片**：关键帧不能充当动作录像。本项目在 MuJoCo `_step` 中按仿真时间
   30 FPS 采样；`summary.mp4` 才是稀疏摘要。
9. **中文终端乱码**：CMD 可先执行 `chcp 65001` 和 `set PYTHONUTF8=1`；PowerShell 7
   通常默认 UTF-8。
10. **Hugging Face 警告**：未登录也能下载 SAM2；配置 `HF_TOKEN` 只影响限速，不影响模型。

更完整的安装和实验说明见 [Windows setup](docs/WINDOWS_SETUP.md) 与
[experiment protocol](docs/EXPERIMENT.md)。

## 来源与许可

项目代码采用 [MIT License](LICENSE)。第三方组件和资产保留各自许可：

- 流程参考：[VLM_Grasp_Interactive](https://github.com/hangtingLiu/VLM_Grasp_Interactive)，
  未复制其实现；
- UR5e 与 Robotiq 2F-85：[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)，
  随附各模型许可；
- 苹果/香蕉/鸭梨：[YCB Object and Model Set](https://www.ycbbenchmarks.com/)，本仓库使用的
  扫描网格来自标记为 CC BY 4.0 的 `ai-habitat/ycb` 镜像，详见
  [`graspfruit/assets/ycb`](graspfruit/assets/ycb/);
- SAM2：Apache-2.0；
- GraspNet baseline、API 和 checkpoint：遵循各自官方许可，其中 baseline/checkpoint
  仅限非商业研究用途，源码与权重不随本仓库再分发。

公开发布或商用前，请自行复核所有第三方条款。
