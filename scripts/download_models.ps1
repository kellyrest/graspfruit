param([string]$CheckpointUrl)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force checkpoints\graspnet | Out-Null
if (-not $CheckpointUrl) {
    throw "Pass the official checkpoint-rs.tar URL explicitly. The GraspNet license requires user acceptance and the repository intentionally does not mirror the weight."
}
Invoke-WebRequest -Uri $CheckpointUrl -OutFile checkpoints\graspnet\checkpoint-rs.tar
Write-Host "Saved checkpoints\graspnet\checkpoint-rs.tar"

