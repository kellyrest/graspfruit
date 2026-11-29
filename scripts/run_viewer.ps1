<#
.SYNOPSIS
    Launch an interactive MuJoCo 3D viewer demo in your local Windows desktop.
.EXAMPLE
    .\scripts\run_viewer.ps1
    .\scripts\run_viewer.ps1 -Command "把较小的苹果放进蓝色篮子" -Seed 7
    .\scripts\run_viewer.ps1 -SortAll -Seed 7
#>
param(
    [string]$Command = "把离香蕉最近的苹果放进蓝色篮子",
    [int]$Seed = 7,
    [ValidateSet("som_3d", "direct_bbox")]
    [string]$GroundingMode = "som_3d",
    [ValidateSet("clip", "hsv")]
    [string]$SemanticBackend = "clip",
    [ValidateSet("physics", "assist")]
    [string]$GraspMode = "physics",
    [ValidateSet("rrt_connect", "direct")]
    [string]$MotionPlanner = "rrt_connect",
    [string]$EnvRoot = "",
    [switch]$SortAll,
    [switch]$Record
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not $EnvRoot -and $env:CONDA_PREFIX) {
    $EnvRoot = $env:CONDA_PREFIX
}
$Python = "python"
if ($EnvRoot -and (Test-Path (Join-Path $EnvRoot "python.exe"))) {
    $Python = Join-Path $EnvRoot "python.exe"
    $env:PATH = "$EnvRoot;$EnvRoot\Library\mingw-w64\bin;$EnvRoot\Library\usr\bin;$EnvRoot\Library\bin;$EnvRoot\Scripts;$env:PATH"
}
$env:PYTHONUTF8 = "1"

$ArgsList = @(
    "-m", "graspfruit.demo",
    "--seed", "$Seed",
    "--grounding-mode", $GroundingMode,
    "--semantic-backend", $SemanticBackend,
    "--grasp-mode", $GraspMode,
    "--motion-planner", $MotionPlanner
)
if ($SortAll) {
    $ArgsList += "--sort-all"
} else {
    $ArgsList += @("--command", $Command)
}
if ($Record) {
    $ArgsList += "--record"
}

Write-Host "[GraspFruit Viewer] Starting MuJoCo 3D demo..." -ForegroundColor Cyan
Write-Host ("  python " + ($ArgsList -join " ")) -ForegroundColor DarkGray
& $Python @ArgsList
