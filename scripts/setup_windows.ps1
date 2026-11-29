param(
    [string]$Python = "python",
    [switch]$SkipSam,
    [switch]$SkipGraspNet
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw "cl.exe not found. Run this script from an x64 VS 2022 Developer PowerShell."
}
if (-not (Get-Command nvcc.exe -ErrorAction SilentlyContinue)) {
    throw "nvcc.exe not found. Install CUDA Toolkit 12.8 and reopen the developer shell."
}
$env:TORCH_CUDA_ARCH_LIST = "8.9"
$env:MAX_JOBS = "2"
# PyTorch's Windows extension builder requires this when vcvars64.bat has
# already initialized MSVC. Without it, cpp_extension aborts before compiling.
$env:DISTUTILS_USE_SDK = "1"

# Revisions used by the validated Windows build. Updating one of these is a
# deliberate compatibility change and should be followed by a full smoke test.
$samRevision = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
$graspNetRevision = "280c215129f759ed8649cb4e89fc5dfee55f4f80"
$graspNetApiRevision = "eb57dd2092d8dbe05312a29c3d0c22f3226efbfc"

function Invoke-CheckedPython {
    & $Python @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: $Python $($args -join ' ')"
    }
}

function Get-PinnedRepository {
    param([string]$Url, [string]$Path, [string]$Revision)
    if (-not (Test-Path $Path)) {
        git clone $Url $Path
        if ($LASTEXITCODE -ne 0) { throw "git clone failed: $Url" }
    }
    git -C $Path checkout $Revision
    if ($LASTEXITCODE -ne 0) { throw "git checkout failed: $Path at $Revision" }
}

Invoke-CheckedPython -m pip install -e ".[sim,dev]"
New-Item -ItemType Directory -Force -Path third_party, checkpoints\graspnet | Out-Null

if (-not $SkipSam) {
    Get-PinnedRepository "https://github.com/facebookresearch/sam2.git" "third_party\sam2" $samRevision
    Invoke-CheckedPython -m pip install -e third_party\sam2
}

if (-not $SkipGraspNet) {
    Get-PinnedRepository "https://github.com/graspnet/graspnet-baseline.git" "third_party\graspnet-baseline" $graspNetRevision
    Get-PinnedRepository "https://github.com/graspnet/graspnetAPI.git" "third_party\graspnetAPI" $graspNetApiRevision
    Invoke-CheckedPython scripts\patch_graspnet_windows.py third_party\graspnet-baseline
    Invoke-CheckedPython scripts\patch_graspnetapi_windows.py third_party\graspnetAPI
    Invoke-CheckedPython -m pip install --no-build-isolation -e third_party\graspnet-baseline\pointnet2
    Invoke-CheckedPython -m pip install -e third_party\graspnetAPI
    # autolab-core declares the abandoned pyreadline 2.1 package. On Python
    # 3.11 it shadows the standard readline fallback and crashes pytest/imports
    # via collections.Callable. GraspNet inference does not use it.
    Invoke-CheckedPython -m pip uninstall -y pyreadline
}

Write-Host "Setup complete. Download checkpoint-rs.tar into checkpoints\graspnet, then run:"
Write-Host "  python -m graspfruit.env_check --strict"

