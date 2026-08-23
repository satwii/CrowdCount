param([switch]$SkipBuild)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw "docker-compose.yml validation failed" }

if ($SkipBuild) {
    docker compose up -d
} else {
    docker compose up -d --build
}
if ($LASTEXITCODE -ne 0) { throw "Docker services failed to start" }

docker exec namenode hdfs dfs -mkdir -p `
    /user/crowd_project/raw_data `
    /user/crowd_project/silver_index `
    /user/crowd_project/gold_pred `
    /user/crowd_project/checkpoints
if ($LASTEXITCODE -ne 0) { throw "HDFS directory creation failed" }

docker exec namenode hdfs dfs -chmod -R 775 /user/crowd_project
docker compose ps
Write-Host "CrowdPulse infrastructure is ready. Topics: crowd-frames, crowd-metrics."

