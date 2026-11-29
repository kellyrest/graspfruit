# Windows 安装与故障排查

## 已验证的目标组合

- Windows 11 x64
- Python 3.11
- PyTorch 2.10.0 + CUDA 12.8 wheel
- CUDA Toolkit 12.8
- Visual Studio 2022 v143，MSVC 14.39 工具集
- `TORCH_CUDA_ARCH_LIST=12.0`（RTX 5060）

创建 Conda 环境后，先安装与 CUDA 12.8 匹配的 PyTorch wheel：

```powershell
python -m pip install torch==2.10.0 torchvision==0.25.0 `
  --index-url https://download.pytorch.org/whl/cu128
```

PyTorch wheel 自带运行时，但编译 PointNet++ 仍需要 Toolkit 中的 `nvcc.exe`。从 VS Installer
添加“使用 C++ 的桌面开发”和 v143 14.39 工具集，然后从 VS Developer PowerShell 运行
安装脚本。若默认 `cl.exe` 为 19.4x，请通过对应 14.39 工具集的开发命令行启动，而不是
使用 `--allow-unsupported-compiler`。

## 权重

SAM2 检查点由 Hugging Face 在首次加载时获取。GraspNet 权重需要用户从官方 README
接受非商业研究许可后下载：

```powershell
powershell scripts/download_models.ps1 -CheckpointUrl "官方 checkpoint-rs.tar 直链"
```

仓库不会镜像或提交该权重。

### 从本地加载 SAM2

如果 Hugging Face 连接持续超时或返回 502，可以从 Meta 官方地址下载同一版本的
[sam2.1_hiera_base_plus.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt)，
放到 `checkpoints/sam2/sam2.1_hiera_base_plus.pt`，无需解压。

在仓库根目录的 PowerShell 7 中设置本地路径：

```powershell
$env:GRASPFRUIT_SAM_CHECKPOINT = (Resolve-Path checkpoints\sam2\sam2.1_hiera_base_plus.pt).Path
python -c "from graspfruit.config import load_config; from graspfruit.segmentation import SAM2Segmenter; SAM2Segmenter(load_config().sam); print('SAM2 本地权重加载成功')"
python -m graspfruit.demo --command "把香蕉左边较小的苹果放进蓝色篮子" --seed 7 --record
```

设置后，SAM2 使用本地权重，不再请求 Hugging Face；VLM 仍通过原有 API 配置调用。
也可以在自定义 YAML 的 `sam.checkpoint` 中指定路径。环境变量中的非空值优先，且仅对
当前终端及其子进程生效；未设置本地路径时仍使用 Hugging Face 加载。

## 技术闸门

```powershell
python -m graspfruit.env_check --strict
python -c "import pointnet2._ext"
python -m pytest tests/test_simulation_smoke.py
```

只有三项均通过才运行真实模型演示。PointNet++ 构建失败时，先核对 `nvcc --version`、
`where cl`、PyTorch 的 `torch.version.cuda` 是否都是同一 CUDA 12.8/MSVC 193x 组合。
