# GraspFruit 全流程阅读指南

本文沿着一次实际抓放的调用顺序，解释指令、图像、点云、抓取位姿和验证证据如何在项目中流动。内容以当前工作区源码为准，阅读核对日期为 **2026-10-10**；示例数据只用于说明格式，不代表一次运行结果。安装步骤见 [Windows 环境说明](WINDOWS_SETUP.md)。

**先记住一句话：GraspFruit 用云端 VLM 选择水果，用本地 SAM2 提取目标区域，用 GraspNet 与 RGB-D 几何方法生成抓取候选，再由 IK 和 MuJoCo 控制器执行，最后根据新图像决定是否成功。**

建议先读第 1–3 节建立整体认识，再读第 4–9 节理解单件闭环，最后结合第 12 节的运行产物回看源码。

## 目录

1. [项目做什么，能力到哪里](#s01)
2. [目录结构与代码阅读顺序](#s02)
3. [启动时组装了哪些组件](#s03)
4. [数据如何在模块之间流动](#s04)
5. [GROUND 与 SEGMENT：从指令到目标区域](#s05)
6. [PLAN_GRASP：从目标点云到可执行候选](#s06)
7. [PICK 与 PLACE：位姿如何变成机器人运动](#s07)
8. [VERIFY：凭什么判定抓取和放置成功](#s08)
9. [失败、缓存与重试](#s09)
10. [单件、全量分拣、批实验和 mock 的区别](#s10)
11. [配置与运行入口](#s11)
12. [怎样阅读一次运行的证据](#s12)
13. [与 VLA 的关系，以及当前实现边界](#s13)
14. [带着问题回到源码](#s14)

<a id="s01"></a>

## 1. 项目做什么，能力到哪里

当前场景包含 UR5e 机械臂、Robotiq 2F-85 夹爪、桌面上的 3 个苹果、3 根香蕉、3 只青绿色鸭梨，以及蓝色和绿色两个收集框。水果外观来自 YCB 扫描网格；机器人资产来自 MuJoCo Menagerie。

项目支持的核心动作是**选择一个水果并抓起，搬运到指定类别对应的框，再释放**。类别路线由数据模型强制约束：

| 水果类别 | 内部名称 | 目标框 |
|---|---|---|
| 苹果 | `apple` | `blue_bin` |
| 香蕉 | `banana` | `green_bin` |
| 鸭梨 | `pear` | `green_bin` |

自然语言可以描述左右、大小或物体间关系，例如“把较小的苹果放进蓝色篮子”。这种消歧依赖 VLM 对当前图像的理解，并不意味着所有关系指令都能稳定完成。若指令要求苹果进入绿框，当前 schema 不接受该路线。

项目还提供同一场景内逐件分拣全部九个水果、多随机种子的单件实验、机器人动作验证和不加载正式感知模型的开发模式。现有动作接口没有实现推、插接、折叠或任意位置摆放，也没有提供真实机械臂驱动。

<a id="s02"></a>

## 2. 目录结构与代码阅读顺序

```text
GraspFruit/
├── README.md                    快速入口、安装和演示
├── pyproject.toml               Python 包、依赖与命令行入口
├── environment-windows.yml      Windows Conda 环境
├── graspfruit/                  项目主体
│   ├── demo.py                  组装组件、选择运行模式、关闭资源
│   ├── config.py                配置模型、YAML 合并和环境变量覆盖
│   ├── configs/default.yaml     默认配置
│   ├── models.py                共享数据结构与状态枚举
│   ├── protocols.py             各模块应实现的接口
│   ├── pipeline.py              单件闭环、验证顺序、恢复和重试
│   ├── vlm.py                   云端视觉语言定位与 JSON 校验
│   ├── segmentation.py          SAM2 分割和关键帧跟踪
│   ├── geometry.py              深度反投影、坐标和姿态变换
│   ├── grasping.py              GraspNet、几何顶抓与候选过滤
│   ├── scene_builder.py         动态构建机器人、桌面、水果、框和相机
│   ├── simulation.py            RGB-D 渲染、IK、抓放控制、录制
│   ├── verification.py          抓取与放置的视觉验收
│   ├── sorting.py               同一场景的九件分拣协调
│   ├── batch.py                 多种子单件实验
│   ├── artifacts.py             图片、深度、日志、结果和视频
│   ├── env_check.py             环境与依赖检查
│   └── assets/                  机器人模型、水果网格、纹理和许可
├── scripts/                     Windows 安装、补丁、下载和机器人验证
├── tests/                       数据契约、过滤、闭环和环境等检查
├── docs/                        安装、实验说明、媒体和本文
├── third_party/                 安装后获得的 SAM2 / GraspNet / API 源码
├── checkpoints/                 本地模型权重
└── runs/                        每次运行生成的证据
```

`third_party/`、`checkpoints/` 和 `runs/` 是本地依赖或产物，不随项目源码完整提交。项目本身负责把预训练模型、几何方法、机器人环境和验证器连接起来。

第一次读代码建议遵循下列顺序，不必从大型模型开始：

| 顺序 | 阅读入口 | 要回答的问题 |
|---|---|---|
| 1 | [demo.py](../graspfruit/demo.py)：`build_pipeline()` | 正式模式、mock 和全量模式分别组装什么？ |
| 2 | [models.py](../graspfruit/models.py)、[protocols.py](../graspfruit/protocols.py) | 模块之间究竟传哪些数据？ |
| 3 | [pipeline.py](../graspfruit/pipeline.py)：`ClosedLoopPipeline.run()` | 一次尝试的顺序和失败去向是什么？ |
| 4 | [vlm.py](../graspfruit/vlm.py)、[segmentation.py](../graspfruit/segmentation.py) | 指令怎样成为目标框和掩码？ |
| 5 | [geometry.py](../graspfruit/geometry.py)、[grasping.py](../graspfruit/grasping.py) | 像素怎样成为三维抓取位姿？ |
| 6 | [simulation.py](../graspfruit/simulation.py)、[scene_builder.py](../graspfruit/scene_builder.py) | 机器人如何移动，场景提供哪些先验？ |
| 7 | [verification.py](../graspfruit/verification.py)、[artifacts.py](../graspfruit/artifacts.py) | 成功证据怎样产生、怎样保存？ |
| 8 | [sorting.py](../graspfruit/sorting.py)、[batch.py](../graspfruit/batch.py) | 多件和多场景怎样组合单件闭环？ |

<a id="s03"></a>

## 3. 启动时组装了哪些组件

主要入口是 `python -m graspfruit.demo`。安装包后，`graspfruit` 命令也指向同一个 `main()`。

`demo.build_pipeline()` 完成以下组装：

1. 解析命令行，加载配置；`--sort-all` 与 `--command` 互斥。不指定两者时，从终端读取一条指令。
2. 创建 `RunArtifacts` 运行目录，构造 `MujocoFruitEnv`，按种子重置水果场景并等待初始状态稳定。
3. 若指定 `--record`，注册两路相机录制回调。录制从重置之后开始。
4. 正式模式构造 `OpenAICompatibleVLM`、`SAM2Segmenter`、`GraspNetPlanner`；开发模式替换这三个对象。
5. 将它们与机器人环境、`VisualVerifier`、产物记录器注入 `ClosedLoopPipeline`。
6. 单件模式直接运行流水线；全量模式交给 `SortAllCoordinator` 逐件创建流水线。
7. 输出 JSON 结果并关闭环境。正常完成返回退出码 `0`，任务失败返回 `2`；入口捕获的部分环境错误返回 `3`。

这是一种接口组合：`pipeline.py` 面向 `protocols.py` 中的接口调度组件，并不直接操作 SAM 或 GraspNet 的网络层。

<a id="s04"></a>

## 4. 数据如何在模块之间流动

下面以“把较小的苹果放进蓝色篮子”为例。图中的箭头代表实际交换的数据，而不是模型之间传递隐藏特征。

```mermaid
flowchart TD
    C[中文指令] --> V[云端 VLM]
    E[MuJoCo overview 相机] --> O[Observation: RGB / 深度 / 内外参]
    O -->|RGB| V
    V -->|GroundingDecision: 目标框 / destination| S[SAM2 图像分割]
    O -->|RGB-D| S
    S -->|目标掩码| P[GraspNet + RGB-D 顶抓 + 过滤]
    O -->|深度 / 内外参| P
    P -->|有序 GraspCandidate 列表| R[IK + 关节控制器]
    V -->|destination: 蓝框或绿框| R
    R -->|抓取 / 放置| E
    E --> A[动作后的 RGB-D]
    O --> K[光流 + SAM2 关键帧重分割]
    S --> K
    A --> K
    K --> Q[视觉验证器]
    A --> Q
    O --> Q
    Q --> D[完成或进入恢复与重试]
```

关键数据都定义在 [models.py](../graspfruit/models.py)：

| 数据 | 主要字段 | 意义 |
|---|---|---|
| `Observation` | `rgb`、`depth_m`、`intrinsics`、`camera_to_world`、`timestamp` | 一次相机观察；默认 RGB 为 480×640×3，深度为同分辨率米制数组 |
| `GroundingDecision` | `target_name`、`bbox_norm`、`destination`、`confidence`、`reasoning` 等 | VLM 选择哪个水果以及进入哪个框 |
| `SegmentationResult` | `mask`、`quality`、`center_xy`、有效深度数量和比例 | 目标像素区域及其质量 |
| `GraspCandidate` | `pose_camera`、`pose_world`、`width`、`score`、`filters_passed` | 一个抓取中心和姿态；两个位姿均为 4×4 矩阵 |
| `VerificationEvidence` | `success`、`confidence`、`reason`、`measurements` | 一次验抓或验放的判断与测量值 |
| `ExecutionResult` | `status`、`attempts`、`failure_stage`、`evidence`、`metrics` | 单件任务的最终结果 |

“6D 抓取”指三维位置和三维朝向，不是六个机器人关节角。4×4 位姿矩阵中，左上 3×3 部分描述旋转，右上 3×1 部分描述位置；夹爪开口宽度单独保存。机器人还要通过 IK 将末端位姿转换为关节目标。

实际的单件顺序是：

```text
before = observe()
decision = ground(command, before.rgb)          # 部分重试会复用 decision
mask = segment(before, decision.bbox_pixels())
candidates = plan(before, mask, excluded_poses)
execute_pick(candidates[0])
after_pick = observe()
pick_track = track(before, after_pick, mask)
verify_pick(before, after_pick, mask, pick_track)
execute_place(decision.destination)
after_place = observe()
place_track = track(after_pick, after_place, pick_track 或原 mask)
verify_place(after_pick, after_place, destination, place_track)
```

这段伪代码省略了记录、错误处理和函数参数细节，但保留了关键帧关系：**验放对比的是抬起后与放置后的图像，不是最初抓取前的图像。**

<a id="s05"></a>

## 5. GROUND 与 SEGMENT：从指令到目标区域

### 5.1 VLM 解决“选哪一个”，不输出动作

[OpenAICompatibleVLM.ground()](../graspfruit/vlm.py) 将 RGB 编为 JPEG，通过 OpenAI-compatible 的 `chat.completions.create()` 发送系统提示、图像和中文指令。默认模型为 `qwen3-vl-plus`。

以下是一个格式示意，框位置和置信度均为假设值：

```json
{
  "target_name": "apple",
  "attributes": ["较小"],
  "relation": "与其他苹果比较大小",
  "reasoning": "选择待分拣区内较小的苹果",
  "bbox_norm": [0.30, 0.35, 0.42, 0.50],
  "destination": "blue_bin",
  "confidence": 0.90
}
```

`bbox_norm` 是相对于图像宽高的 `[x1, y1, x2, y2]`，范围为 `[0,1]`。项目先提取 JSON，再用 Pydantic 检查框面积、类别、目标框路线与字段范围；`ground()` 还要求置信度至少为 `0.35`。

Prompt 要求排除已入篮水果并用属性、关系消歧；这些要求依赖模型遵循指令。JSON 校验不能证明框真的圈中了语义上正确的那个水果。

下游直接消费 `bbox_norm` 和 `destination`。`target_name` 用于类别与路线校验；`reasoning`、`attributes`、`relation` 主要保存供查看，不会作为自然语言控制程序继续执行。

默认 `repair_attempts=1` 表示**同一次 `ground()` 最多初次请求加一次输出修复**。这与整条流水线重新尝试是两层机制。API 异常或修复耗尽后，组件抛出 `GROUND` 阶段错误。

### 5.2 SAM2 解决“哪些像素属于它”

[SAM2Segmenter.segment()](../graspfruit/segmentation.py) 使用 `SAM2ImagePredictor`。默认模型是 `facebook/sam2.1-hiera-base-plus`，也支持配置本地 checkpoint。

它把目标框转换成像素坐标、扩张默认 8 像素并裁到图像边界，然后运行框提示多掩码预测。掩码选择综合考虑：

```text
0.5 × SAM 模型分数
+ 0.3 × 掩码落在提示框内的比例
+ 0.2 × 有效深度比例
− 连通碎片惩罚
```

最终掩码默认至少有 250 个像素，有效深度比例至少为 `0.65`。这些门槛用于阻止过小、碎裂或缺少三维信息的区域直接进入抓取规划。

VLM 框给出粗略范围；SAM2 掩码去掉框中的桌面或相邻物体，决定从深度图中抽取哪些三维点。SAM2 本身并不理解“较小的苹果”这条完整任务。

### 5.3 `track()` 是关键帧重分割

当前跟踪流程为：

```text
原掩码内采样点
→ LK 稀疏光流估计新位置
→ 有效点终点的中位位置
→ SAM2 在新图像上接受一个正点提示
→ 得到新掩码或返回 None
```

因此这里使用的是**光流加 SAM2 图像预测器**，没有启用 SAM2 视频预测器的连续记忆。它在抓后、放后两个关键时刻帮助验证目标运动；不构成实时视觉伺服。光流不足、提示越界或分割失败时允许返回 `None`，验证器仍可根据图像或深度变化判定。

<a id="s06"></a>

## 6. PLAN_GRASP：从目标点云到可执行候选

入口是 [GraspNetPlanner.plan()](../graspfruit/grasping.py)。应把它理解成包含网络与几何方法的规划器，而不仅是一次神经网络调用。

### 6.1 RGB-D 怎样变成目标点云

对像素 `(u,v)` 及其深度 `z`，使用相机内参反投影：

```text
x = (u − cx) × z / fx
y = (v − cy) × z / fy
点的相机坐标 = [x, y, z]
```

项目先构造整张图对应的有组织点云，过滤非有限深度及 `0.05–2.5 m` 范围外的点，再与 SAM 掩码求交集。目标有效点少于 100 个时，规划失败。

目标点云默认采样 12,000 点，不足时重复采样。**GraspNet 接收的是 XYZ 坐标，不接收指令、VLM 隐藏特征或 RGB 颜色。** 对它而言，上游已经选好了要抓的几何区域。

相机点转换到世界坐标的关系是：

```text
p_world = camera_to_world × [x, y, z, 1]
T_world_grasp = camera_to_world × T_camera_grasp
```

### 6.2 GraspNet 的网络结构怎样服务抓取

以下结构对应本项目所用的 GraspNet baseline 推理配置。详细实现位于安装后的 `third_party/graspnet-baseline/models/`。

```text
目标 XYZ：B×12000×3
  ↓ PointNet++ SSG backbone
SA 点数：2048 → 1024 → 512 → 256
SA 通道： 128 →  256 → 256 → 256
两层特征传播恢复至 1024 个 seed，每个 seed 256 维
  ↓ ApproachNet
每个 seed：2 类 objectness + 300 个接近方向的分数
  ↓ 选择接近方向，CloudCrop 从原始 XYZ 裁取局部圆柱邻域
4 个抓取深度，每个邻域采样 64 点
共享 MLP 3→64→128→256，池化后 B×256×1024×4
  ↓ OperationNet / ToleranceNet
12 个平面内角度 × 4 个深度上的分数、角度选择、宽度、容差
  ↓ pred_decode
逐深度选择角度，再按评分选择深度；前景过滤、分数结合容差
  ↓ 一组相机坐标系中的 6D 抓取候选
```

这里的 `B` 是 batch size，项目推理通常为 1。SA 是逐层下采样并聚合局部特征，FP 将特征传播回较密的点集；seed 是用于产生抓取提案的采样点。四个深度配置为 `0.01/0.02/0.03/0.04 m`。CloudCrop 重新使用原始 XYZ 和所选方向建立局部几何区域，并不是简单把 backbone 的特征直接送入动作头。

解码时，先在每个 seed 的每个深度上按角度分类选择角度，再按对应抓取评分选择深度，最后让分数乘以 `tolerance / 0.05`。网络解码还包含抓取插入深度、固定 `0.02 m` 的抓取高度，以及调整并截断的宽度。

项目将其中的中心、三维旋转和宽度等信息组织成 `GraspCandidate`，再做过滤。它**不输出关节轨迹、连续控制动作或完整搬运策略**；这些由项目后续代码完成。

### 6.3 网络候选如何过滤

网络输出之后，规划器按下列约束缩小候选集合：

| 检查 | 当前作用 |
|---|---|
| 全场景点云碰撞检测 | 用整张深度图的有效点云检查网络候选周围的夹爪几何，不只看目标点云 |
| NMS 与网络评分 | 减少重复抓取，再整理网络候选顺序 |
| 夹爪宽度 | 默认下限 `0.015 m`；允许网络宽度有 `0.015 m` 容差，保存值上限为 `0.085 m` |
| 目标掩码 | 抓取中心投影必须落在腐蚀后的目标掩码内 |
| 接近方向 | GraspNet 接近轴与世界向下方向夹角默认不超过 60° |
| 失败位姿排除 | 避开与先前失败抓取同时满足距离 < `0.035 m`、角差 < 20° 的姿态 |
| IK 可达性 | 依次检查预抓取、抓取和抬升三个端点 |
| `path_is_clear()` | 当前只检查工作区范围，详见第 7 节 |

宽度字段用于候选约束和记录；当前执行层通过开爪/闭爪命令控制夹爪，没有按每个候选宽度生成精细开口序列。

### 6.4 为什么实际首选可能不是网络最高分

规划器还会在**每次规划**中生成一个 RGB-D 顶抓候选。方法虽然名为 `_top_down_fallback()`，实际逻辑会让可行顶抓优先于网络候选。

顶抓分支找到目标掩码距离变换中最内部的像素，读取该处深度，构造向下抓取并尝试若干偏航角。这样可避免香蕉弯曲内侧的空白处成为抓取中心。抓取高度取视觉表面高度减 `0.025 m`，最低限制为 `0.065 m`。

它检查失败位姿、三个端点 IK 和工作区条件。若可行，候选带有 `rgbd_top_down_primary` 标记，并排在列表最前面；这一分支没有再次经过网络候选使用的点云碰撞检测器。剩余网络候选按接近目标点云中心的程度排序，网络分数作为辅助项。

因此阅读 `attempt_<n>_grasps.json` 时，要同时看 `filters_passed` 和顺序：

- 有 `rgbd_top_down_primary`：该候选来自几何顶抓分支。
- 网络分支候选：来自 GraspNet，再经过其过滤链。
- `score` 不是统一的成功概率；顶抓的占位分数也不能与网络分数直接比较。

流水线执行的是最终列表的 `candidates[0]`。正式模式仍执行 GraspNet 推理，但不能据此把每次动作描述为“GraspNet 最高分抓取”。

<a id="s07"></a>

## 7. PICK 与 PLACE：位姿如何变成机器人运动

### 7.1 三种坐标约定

像素坐标 `(u,v)` 先通过深度变成相机坐标，再通过外参变成世界坐标。这里还有两组需要转换的方向约定：

| 来源 | 方向约定 | 项目处理 |
|---|---|---|
| MuJoCo 相机 | `−Z` 看向场景、`+Y` 向上 | 通过 `diag(1,−1,−1)` 转成 OpenCV 的 `+Z` 向前、`+Y` 向下 |
| GraspNet 抓取坐标 | 局部 `+X` 为接近轴 | 在机器人适配层转成 TCP 局部 `+Z` 为接近轴 |

GraspNet 到 Robotiq `gripper_pinch` TCP 的固定旋转为：

```text
GRASPNET_TO_TCP = [[ 0, 0, 1],
                  [ 0, 1, 0],
                  [-1, 0, 0]]
R_tcp = R_graspnet × GRASPNET_TO_TCP
```

TCP 是工具中心点，这里对应夹爪模型的 `gripper_pinch` site，是机器人控制的末端参考位置。转换时抓取中心的平移保持不变。忽略这一步，会让正确的抓取方向变成错误的腕部姿态。相关实现与约定见 [simulation.py](../graspfruit/simulation.py)。

### 7.2 抓取执行顺序

`MujocoFruitEnv.execute_pick()` 执行以下步骤：

```text
位姿转换为 TCP 目标
→ 开爪
→ 到预抓取位姿：沿接近方向反向偏移 0.11 m
→ 到抓取位姿
→ 闭爪并检查夹爪垫接触
→ 启用抓持辅助
→ 沿世界 +Z 抬升 0.18 m
```

IK 即逆运动学：根据期望的末端位置与朝向反求关节角。项目使用阻尼最小二乘法求解位置和旋转误差，并限制关节范围。规划使用独立的 `_planning_data`，避免 IK 迭代修改 Viewer 正在显示的执行状态。

实际移动将 IK 关节目标通过平滑插值交给位置控制器，再保持目标并检查关节与 TCP 的收敛，必要时做有限补偿。这些动作由程序和几何控制生成，不是神经网络逐步预测的动作序列。

### 7.3 抓持辅助意味着什么

闭爪后，`_attach_nearest()` 找到距离 TCP 不超过 `0.10 m` 的最近水果，并要求该水果与夹爪垫发生至少一次接触。没有接触会报告 `PICK` 失败。

通过接触检查后，环境保存水果相对 TCP 的变换。随后 `_follow_tcp()` 在每个仿真步更新水果位姿并清零速度，让它随 TCP 移动；开爪释放时解除跟随。

因此当前搬运包含**接触触发的位姿跟随辅助**，不能把持物阶段解释为完全靠摩擦维持的纯物理抓持。接触检查也不等于双指都接触、力闭合或语义目标身份验证。这里的环境内部确实读取水果 body 状态，用于接触关联和辅助持物；应与视觉规划器获取目标位置的方式区分。

### 7.4 放置使用固定果篮坐标

`execute_place(destination)` 将 `blue_bin` 或 `green_bin` 映射为场景中的固定框坐标；VLM 不负责输出框的三维位置。

环境按已放置数量轮换框内落点，蓝框预设 3 个偏移点，绿框预设 6 个。它搜索若干向下 TCP 姿态的偏航角并做 IK 选择，再到框上方 `z=0.35 m`，下降至 `z=0.20 m` 释放、等待、撤离并返回安全位。

### 7.5 “路径检查”的实际边界

`grasp_path_is_reachable()` 检查预抓取、抓取、抬升端点的连续 IK 可达性；它不验证所有插值中间状态的碰撞。

`path_is_clear()` 当前只判定抓取点是否位于以下世界坐标范围：

```text
−0.10 < x < 0.88
−0.62 < y < 0.62
 0.035 < z < 0.65
```

网络候选的点云碰撞检查、端点 IK 和工作区过滤提供了不同约束，但并不等价于完整机械臂轨迹碰撞规划。

<a id="s08"></a>

## 8. VERIFY：凭什么判定抓取和放置成功

入口是 [VisualVerifier](../graspfruit/verification.py)。运行验收使用前后 RGB-D 和关键帧跟踪结果；不使用水果 body 位姿判定视觉成功，但验放会用固定果篮位置和范围先验。

### 8.1 验抓：原目标区域是否发生抓离变化

在抓前目标掩码内，代码计算：

- `changed_ratio`：灰度变化大于 20 的像素比例。
- `rgb_changed_ratio`：RGB 向量差大于 40 的像素比例。
- 若跟踪有效，计算目标中心位移，门槛为 `max(5, 0.6 × sqrt(原掩码面积 / π))` 像素。

通过条件为：

```text
changed_ratio > 0.35
且满足以下任一项：
  跟踪结果为 None
  跟踪中心位移超过门槛
  原区域充分清空：changed_ratio > 0.35 且 rgb_changed_ratio > 0.55
```

它得到的是图像变化符合目标被抓离的证据，没有直接测量抓持力、物体重量或夹爪内物体身份。跟踪丢失也不是单独的失败条件。

### 8.2 验放：目标框区域是否出现新增深度变化

优先判断抬起后与释放退回后的两张深度图：

1. 将固定目标框的世界范围投影到图像。
2. 在两帧深度都有效的像素中，寻找绝对深度差大于 `0.01 m` 的区域。
3. 最大连通区域至少为 45 像素时判定成功。
4. 深度差分不足时，若目标跟踪中心距离框投影中心小于 105 像素，也可通过。

这是一种区域变化或位置接近的启发式验收，不是严格的物体几何包含判定。代码中的成功原因字符串含有 `stationary`，但当前没有通过多个放置后时间点检验静止状态。相机尺寸或视角改变后，固定像素阈值也需要重新评估。

`DONE` 表示程序的验抓和验放条件均通过。若需要判断“究竟是不是指令所指实例、是否完全在正确篮内、是否稳定”，还应结合图像、视频或独立评分检查。

<a id="s09"></a>

## 9. 失败、缓存与重试

默认 CLI 配置 `runtime.max_attempts=5`，指的是**最多 5 次总尝试，即初次加最多 4 次额外尝试**。`ClosedLoopPipeline` 类单独构造时默认是 3，CLI 会传入配置值。

组件用 `PipelineError(stage, message, retryable)` 报告阶段错误。常规流程为：

```mermaid
flowchart TD
    O[观察] --> G[定位或复用定位]
    G --> S[分割]
    S --> P[规划]
    P --> K[抓取]
    K --> VK[验抓]
    VK -->|通过| L[放置]
    L --> VL[验放]
    VL -->|通过| D[DONE]
    G -->|阶段错误| F[错误处理]
    S -->|阶段错误| F
    P -->|阶段错误| F
    K -->|阶段错误| F
    VK -->|未通过| F
    L -->|阶段错误| F
    VL -->|未通过且不可重试| F
    F --> R[已执行动作则尝试恢复安全位]
    R -->|可重试且未到上限| O
    R -->|不可重试或到达上限| X[FAILED]
```

缓存和重试不是每次全部重做：

| 失败情形 | 下一次怎样处理 |
|---|---|
| VLM 定位未成功 | 再观察并重新调用 VLM |
| 分割或规划阶段发生可重试错误 | 保留已成功的定位结果，刷新 RGB-D、掩码和规划 |
| `PICK` 或 `VERIFY_PICK` 失败 | 已选位姿加入排除列表，清空定位缓存，再重新观察和定位 |
| `VERIFY_PLACE` 未通过 | 当前明确设为不可重试，结束单件任务 |
| 其他阶段错误 | 根据 `retryable` 和剩余总尝试次数决定 |
| 非 `PipelineError` 的意外异常 | 外层捕获并尝试安全恢复，写失败结果，不进入常规重试 |

动作后失败会调用 `return_safe()`；恢复会开爪并解除抓持辅助，可能改变水果位置，所以抓取失败后不再复用旧图像框。尚未执行动作时发生感知或规划失败，流水线不会因此发出抓放命令。

正式规划器没有可行候选时应抛出 `PLAN_GRASP` 错误；若一个自定义规划器直接返回空列表，流水线的 `candidates[0]` 会触发意外异常，不能假定它也会进入正常重试。

<a id="s10"></a>

## 10. 单件、全量分拣、批实验和 mock 的区别

| 模式 | 场景与任务 | 模型与结果 |
|---|---|---|
| 单件抓放 | 一个场景，执行一条指令 | 一个 `ClosedLoopPipeline`，写 `result.json` |
| `--sort-all` | 同一场景，按苹果 3 件、香蕉 3 件、梨 3 件逐件执行 | 共享机器人和模型，每件新建闭环，写逐件结果与 `sort_result.json` |
| `batch --seeds 24` | 24 个独立子进程，种子 0–23；每个场景只做一条单件指令，证据目录彼此隔离 | 校验结果归属，分别汇总正式与诊断用 `DONE` 比例，写 `batch_summary.json` |
| `--mock-perception` | 用于调试流程，也可用于前述运行方式 | 替换 VLM、SAM2、GraspNet；结果标记为 mock |

### 10.1 全量模式不是先识别全部实例再统一规划

[SortAllCoordinator](../graspfruit/sorting.py) 采用固定的九件计划。每件重新发出选择待分拣水果的指令，要求排除篮内水果，执行完整单件闭环；任意一件失败立即停止，结束时统一关闭录像。

每件之间不重置场景，也不重新加载模型。它没有建立持久的九个实例 ID 清单，也没有独立清点桌面剩余物体。`sort_result.json` 中的 `completed_items` 表示有多少单件流水线通过，而不是单独依据场景真值统计的入篮数量。

### 10.2 批实验不等于九件分拣

[batch.py](../graspfruit/batch.py) 轮换三条指令：最左边的香蕉、较小的苹果、离香蕉最近的苹果。每个子进程只执行其中一条；`--seeds 6` 表示种子 0–5 共 6 次单件任务，三条指令各出现两次。

每批先生成带 UUID 的唯一 batch ID，再为每个子进程创建独立 episode 目录。批处理生成仅设置 `runtime.run_root` 的 YAML，通过 `demo --config <路径>` 传入；seed、headless 等命令行覆盖保留这一目录设置。证据目录位于 `--output` 指定汇总文件的同级 `batches/` 下，例如：

```text
runs/
├── batch_summary.json
└── batches/<batch_id>/
    ├── batch_summary.json
    ├── episode_000/
    │   ├── config.yaml
    │   ├── stdout.log
    │   ├── stderr.log
    │   └── runs/<timestamp>-seed0/
    │       ├── run.json
    │       ├── result.json
    │       └── events.jsonl
    └── episode_001/...
```

每个子进程结束后，收集器只查它自己的 `runtime.run_root`，要求恰好一份 `result.json`。它核对同目录 `run.json` 的 seed/command、结果的 command 与实际运行目录，并检查结果结构、终态、耗时、抓放证据和退出码；`DONE` 必须对应退出码 0，`FAILED` 必须对应退出码 2。缺少结果记 `NO_RESULT`；多份结果、文件损坏、身份或退出码不匹配等记 `DATA_ERROR`。启动错误保存在 `launch_error` 和 `stderr.log` 中，后续单件仍继续执行。历史任务与其他批次的结果不会被本次收集器读取。

汇总字段分别回答不同问题：

| 字段 | 含义 |
|---|---|
| `episodes` | 所有计划单件数量，缺失或损坏结果仍留在成功率分母中 |
| `valid_results` | 通过完整性、身份和退出码校验的结果数量，包含最终失败、mock 和模式未知结果 |
| `successes` / `success_rate` | 有效且明确 `metrics.mock_mode=false` 的 `DONE` 数量，以及它占所有计划单件的比例 |
| `runner_successes` / `runner_success_rate` | 所有有效 `DONE` 的数量和比例，含 mock 或模式未知结果，仅用于诊断 |
| `no_results` / `data_errors` / `failed_results` | `NO_RESULT`、`DATA_ERROR` 和有效 `FAILED` 的数量 |
| `mock_results` / `unknown_mode_results` | 有效结果中明确为 mock、或缺少明确模式标记的数量，两者均不计正式成功 |
| `formal_experiment` | 本批未请求 mock，且每条结果都有效并明确标记为非 mock |
| `recovered_successes` | 日志确认发生 `RETRY`、最终有效结果为 `DONE` 的数量 |

`mock_mode` 必须为布尔值；已知模式与请求模式冲突记 `DATA_ERROR`，缺少标记则保留未知。逐条结果带有 `config_path`、`stdout_path`、`stderr_path`、`result_path` 和运行目录，可直接定位证据。`retry_events` 来自该单件 `events.jsonl` 的 `RETRY` 事件；`failed_attempts` 保留失败阶段、尝试次数和原因。日志缺失或损坏时，这些重试信息保持未知，并记录 `events_error`。`elapsed_seconds` 是流水线耗时；`subprocess_seconds` 是批处理侧记录的墙钟耗时，包含启动、子进程执行和结果收集。

`accepted` 同时要求 `formal_experiment=true`、至少 24 次计划单件和 `success_rate >= 0.8`。其 `acceptance_scope` 固定为 `runner_status_only`；单件的 `DONE` 仍是当前视觉验证器通过。小样本即使每条都是 `DONE`，批处理也返回退出码 2，表示批次尚未满足验收门槛；逐条是否成功应查看 `episodes_detail`。满足批次门槛时返回 0。

`semantic_review` 初始为 `PENDING`，人工复核数量为 0、语义成功数为未知。应另行对照原图、定位、掩码和抓放后图像，确认选中的具体水果是否符合指令并实际进入正确果篮；运行器比例和 `accepted` 均不能代替语义正确率。

### 10.3 mock 替换了什么

```text
OpenAICompatibleVLM → HeuristicVLM          颜色区域与部分关键词定位
SAM2Segmenter       → BoxSegmenter          框内深度区域与颜色跟踪
GraspNetPlanner      → CentroidGraspPlanner  点云中位位置生成顶抓
```

MuJoCo 场景、机器人执行、视觉验证和产物记录仍然运行。mock 不调用云端 API，也不加载 SAM2 或 GraspNet；候选生成与过滤能力不同，所以不能用 mock 成功证明正式感知链路有效。

<a id="s11"></a>

## 11. 配置与运行入口

### 11.1 配置从哪里来

[load_config()](../graspfruit/config.py) 的覆盖顺序是：

```text
graspfruit/configs/default.yaml
→ --config 指定的 YAML，递归合并
→ 调用方 overrides，CLI 传入 seed / headless / record
→ 指定的环境变量
→ Pydantic 配置校验
```

CLI 会连同参数默认值一起覆盖 `seed/headless/record`，所以这三个值应优先通过命令行指定。其他参数可写在自定义 YAML 中，例如：

```yaml
runtime:
  max_attempts: 5
grasp:
  num_points: 12000
  max_candidates: 30
```

常见参数及含义：

| 配置 | 默认值 | 影响 |
|---|---|---|
| `runtime.max_attempts` | 5 | 单件总尝试上限 |
| `vlm.model` | `qwen3-vl-plus` | 云端定位模型 |
| `vlm.repair_attempts` | 1 | 每次定位内部的输出修复次数 |
| `sam.model_id` | `facebook/sam2.1-hiera-base-plus` | 本地 SAM2 模型 |
| `sam.min_valid_depth_ratio` | 0.65 | 分割结果进入规划的深度质量门槛 |
| `grasp.checkpoint` | `checkpoints/graspnet/checkpoint-rs.tar` | GraspNet 权重 |
| `grasp.num_points` | 12000 | 网络点云输入规模 |
| `simulation.image_width / image_height` | 640 / 480 | 观测分辨率 |
| `simulation.timestep` | 0.002 s | 仿真时间步 |

环境变量包括 `GRASPFRUIT_VLM_API_KEY`、`GRASPFRUIT_VLM_BASE_URL`、`GRASPFRUIT_VLM_MODEL`、`GRASPFRUIT_SAM_CHECKPOINT`。本地 SAM checkpoint 必须与模型配置匹配；指定的本地加载失败不会自动切回在线下载。

API Key 按项目说明从环境变量提供。仅创建 `.env` 文件不会自动加载它，当前 `load_config()` 没有 dotenv 读取逻辑。

### 11.2 推荐的理解顺序与命令

以下是可供阅读后执行的命令；本文编写过程没有运行它们。请在已完成安装的 PowerShell 7 环境中使用。正式 demo 和批实验会调用配置的云端 API。

```powershell
Set-Location 'G:\Codex\GraspFruit'
conda activate graspfruit

# 先检查依赖，再验证机器人动作链
python -m graspfruit.env_check --strict
python scripts/validate_pick_place.py

# 单件正式模式，建议先观察这条闭环
python -m graspfruit.demo --command "把较小的苹果放进蓝色篮子" --seed 7 --headless --record

# 同一场景九件分拣
python -m graspfruit.demo --sort-all --seed 7 --headless --record

# 开发流程验证：不能算正式模型实验
python -m graspfruit.demo --command "把较小的苹果放进蓝色篮子" --seed 7 --headless --mock-perception

# 多场景单件统计
python -m graspfruit.batch --seeds 24
```

`--headless` 关闭 Viewer，仍会离屏渲染感知图像；`--record` 决定是否导出视频。机器人验证脚本不调用 VLM、SAM2、GraspNet，应先用它检查动作基础。完整安装细节与已验证版本请看 [WINDOWS_SETUP.md](WINDOWS_SETUP.md)，实验约定见 [EXPERIMENT.md](EXPERIMENT.md)。

<a id="s12"></a>

## 12. 怎样阅读一次运行的证据

默认运行目录形如 `runs/<YYYYMMDD-HHMMSS>-seed7/`。单件任务正常进入流水线后，逐步产生下列文件；失败较早时，后续阶段的文件可能不存在。

```text
run.json                         指令、种子、创建时间
events.jsonl                     按行保存状态、尝试号、消息、附加字段
grounding.json                   最近一次成功保存的结构化定位
vlm_raw.txt                      对应的原始 VLM 回答
attempt_1_before_rgb.png          抓前 RGB
attempt_1_before_depth.npy        抓前米制深度
attempt_1_mask.png                目标掩码
attempt_1_overlay.png             目标框、掩码和阶段叠加图
attempt_1_grasps.json             过滤和排序后的候选及位姿
attempt_1_after_pick_rgb.png      抬起后的 RGB，配套深度文件
attempt_1_after_place_rgb.png     放置后的 RGB，配套深度文件
result.json                      单件最终状态、失败原因和验证证据
replay.mp4                       开启 record 后的俯视连续动作视频
presentation_replay.mp4          同步的斜前方展示视频
summary.mp4                      稀疏关键帧摘要
```

RGB 和深度文件不是完整 `Observation` 序列化，当前没有随每张图额外保存内外参。重新定位会覆盖同名 `grounding.json` 与 `vlm_raw.txt`，它们也不是所有 API 调用的完整历史。

全量模式的逐件文件直接放在同一目录，用前缀区分，例如：

```text
item_01_apple_grounding.json
item_01_apple_attempt_1_before_rgb.png
item_01_apple_attempt_1_grasps.json
item_01_apple_result.json
item_01_apple_summary.json
...
sort_result.json
```

所有单件共享 `events.jsonl` 和整场视频；事件附加字段中的 `item` 标识所属单件。全量模式主要看 `sort_result.json` 和逐件结果，不能假定根目录一定有一个单件 `result.json`。

建议按以下顺序检查，而不是只观看展示视频：

1. **最终结果**：查看 `status`、实际 `attempts`、`failure_stage`、`reason`、`metrics.mock_mode`；全量任务先看汇总中哪件失败。
2. **定位**：原图中的目标框是否对应指令？类别路线是否正确？VLM 自报置信度是否与图像表现一致？
3. **分割**：`overlay` 和 `mask` 是否漏掉主体，或把相邻水果圈进来？
4. **规划**：候选列表首项来自哪个分支？位姿、宽度及 `filters_passed` 是什么？没有候选时结合事件错误查看过滤原因。
5. **抓放与证据**：对照抓前、抬起后、放后图像和 `evidence.measurements`，确认启发式成功判断是否符合画面。
6. **重试**：从 `events.jsonl` 看是否重新定位、是否排除了失败位姿，以及终止原因。

`replay.mp4` 与 `presentation_replay.mp4` 默认按**仿真时间**以 30 FPS 采样，后者只用于展示。云端等待或模型推理期间仿真未推进的墙钟等待，不会等比例体现在动作视频中。`summary.mp4` 是 4 FPS 的稀疏诊断帧，不能用它判断连续运动是否平滑。

流水线保存了总耗时与 mock 标记，事件中还记录部分阶段耗时。当前结果没有自动汇总全部真值 bbox IoU、SAM IoU 或严格语义成功率。初始化阶段就失败时，可能只有不完整运行目录；视频导出失败也应单独查看事件日志。

<a id="s13"></a>

## 13. 与 VLA 的关系，以及当前实现边界

### 13.1 为什么不能理解成“把 VLA 的 VLM 换成云端 API”

在本项目中，云端接口返回目标框和类别路线。SAM2 接收框提示，GraspNet 接收目标 XYZ 点云，机器人接收几何位姿。它们之间没有传递 VLM 的隐藏 token、神经特征或联合训练的动作条件。

代码中也没有接入 OpenVLA、SmolVLA 或 π0 的动作模型。这里所谓抓取专家是“预测抓取位姿的模型加规则规划器”；执行部分是 IK、预定义抓放阶段与位置控制。它与“根据视觉和语言预测机器人动作”的理解有任务层面的联系，但具体接口和学习方式不同。

| 理解维度 | 当前 GraspFruit |
|---|---|
| 语言在哪里发挥作用 | 云端 VLM 选择目标并输出目标框、路线 |
| 语义如何交给几何模块 | 通过 bbox → mask → XYZ 这一组显式数据 |
| 网络输出什么 | VLM 输出结构化选择；GraspNet 输出单次 6D 抓取候选 |
| 运动在哪里生成 | 本地 IK、关节插值、固定抓放动作阶段 |
| 是否联合训练 | 项目在线串联预训练组件，没有实现端到端联合训练 |
| 闭环发生在哪里 | 抓后、放后重新观察并验证，失败时有限重试 |

不要把“有视觉、有语言、有动作”直接等同于一个端到端 VLA，也不要把 `reasoning` 字符串当作动作头的条件输入。

### 13.2 读代码时最容易误解的六点

| 容易产生的理解 | 当前源码实际行为 |
|---|---|
| 全部动作都由 GraspNet 最高分决定 | 可行 RGB-D 顶抓优先，网络候选作为其他选择 |
| SAM2 在持续跟踪视频 | 使用图像预测器，结合稀疏光流做关键帧重分割 |
| `path_is_clear()` 做完整避障规划 | 当前只是抓取点的工作区范围过滤 |
| MuJoCo 真值在运行时完全不被读取 | 感知规划走 RGB-D；环境的重置、接触关联和持物辅助使用内部状态 |
| 抓起后全靠接触摩擦搬运 | 夹爪垫接触触发后，水果位姿随 TCP 跟随 |
| `DONE` 或九件完成就是独立真值成功率 | 是当前视觉验收与逐件计数通过，仍需核对语义目标与物理结果 |

固定类别路线、固定框位置、单帧区域验收以及辅助抓持共同限定了当前实验的解释范围。若要扩展到真实机械臂、未知容器或更复杂接触任务，需要替换环境适配、校准与动作接口，并重新设计对应验证方法。

<a id="s14"></a>

## 14. 带着问题回到源码

读完后，可以用下面的问题检验自己是否理解了整条链路：

| 问题 | 优先查看 |
|---|---|
| “较小”“左边”这些词在哪里被处理？ | `vlm.py` 的 prompt 与 `ground()`；mock 的关键词逻辑另看 `HeuristicVLM` |
| 模型选错苹果，但框格式正确，会不会被 schema 拒绝？ | `models.py` 的字段校验范围，结合定位图像判断 |
| 为什么目标框不能直接作为点云？ | `segmentation.py` 的掩码与 `grasping.py` 的目标点交集 |
| 为什么 GraspNet 不知道苹果该进蓝框？ | `protocols.py` 的 `plan()` 输入，没有指令或 destination |
| 为什么首项 score 很低却仍被执行？ | `grasping.py` 的顶抓标记与最终排序 |
| 机器人为什么在规划 IK 时不会在 Viewer 里乱动？ | `simulation.py` 的 `_planning_data` 与执行状态区分 |
| 抓后跟踪为空为什么仍可能成功？ | `verification.py` 的验抓逻辑 |
| 分割失败和抓取失败，下一次 VLM 调用为什么不同？ | `pipeline.py` 中 `decision` 缓存与错误分支 |
| 全量分拣为什么每件不重新加载模型？ | `demo.py` 的组件共享与 `sorting.py` 的流水线工厂 |
| 某次完成判断是否可靠，应该看什么？ | 原图、overlay、候选来源、验证测量值、动作视频和结果 JSON |

项目的 [tests](../tests/) 可帮助理解数据校验、掩码质量、候选过滤、坐标约定、闭环成功与重试、全量任务遇错即停等预期行为。测试通过并不替代正式模型和机器人组合运行的验证。

阅读时始终把三条线对齐：**数据线**说明模块收到了什么，**控制线**说明程序接下来做什么，**证据线**说明程序为什么宣布成功或失败。先沿 `demo → pipeline` 把三条线串起来，再深入模型与 IK，理解会更直接。
