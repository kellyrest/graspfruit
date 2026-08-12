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

## 技术闸门

```powershell
python -m graspfruit.env_check --strict
python -c "import pointnet2._ext"
python -m pytest tests/test_simulation_smoke.py
```

只有三项均通过才运行真实模型演示。PointNet++ 构建失败时，先核对 `nvcc --version`、
`where cl`、PyTorch 的 `torch.version.cuda` 是否都是同一 CUDA 12.8/MSVC 193x 组合。
