param(
    [string]$Python = "C:\Users\satwika\anaconda3\python.exe",
    [string]$CpuPython = "ucsd-pipeline\venv\Scripts\python.exe",
    [switch]$SkipTraining,
    [int]$CsrEpochs = 30,
    [int]$P2pEpochs = 200
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $ProjectRoot

& $Python experiments\crowdpulse\check_gpu.py
if ($LASTEXITCODE -ne 0) {
    throw "CUDA is not visible. Follow the diagnostic guidance printed above."
}

if (-not $SkipTraining) {
    Write-Host "[stage 1/8] Fine-tuning CSRNet (progress is printed every 25 batches)..."
    & $Python -u experiments\crowdpulse\train_csrnet_mall.py --epochs $CsrEpochs --batch-size 1 --log-interval 25
    if ($LASTEXITCODE -ne 0) { throw "CSRNet fine-tuning failed" }

    Write-Host "[stage 2/8] Fine-tuning P2PNet..."
    & $Python third_party\p2pnet\train.py `
        --data_root experiments\crowdpulse\artifacts\p2pnet_mall `
        --dataset_file SHHA `
        --resume third_party\p2pnet\weights\SHTechA.pth `
        --no_pretrained_backbone `
        --epochs $P2pEpochs `
        --lr_drop 150 `
        --batch_size 1 `
        --num_workers 0 `
        --eval_freq 5 `
        --lr 0.00005 `
        --lr_backbone 0.000005 `
        --output_dir experiments\crowdpulse\artifacts\p2pnet_finetuned\logs `
        --checkpoints_dir experiments\crowdpulse\artifacts\p2pnet_finetuned\weights `
        --tensorboard_dir experiments\crowdpulse\artifacts\p2pnet_finetuned\tensorboard
    if ($LASTEXITCODE -ne 0) { throw "P2PNet fine-tuning failed" }
}

Write-Host "[stage 3/8] Running CSRNet inference over the complete sequence..."
$CsrWeights = "experiments\crowdpulse\artifacts\csrnet_finetuned\best.pth"
if (-not (Test-Path $CsrWeights)) { $CsrWeights = "workspace\CSRNet.pth" }
& $Python -u experiments\crowdpulse\evaluate_csrnet.py `
    --weights $CsrWeights `
    --split all `
    --output experiments\crowdpulse\artifacts\csrnet_all
if ($LASTEXITCODE -ne 0) { throw "Full-sequence CSRNet inference failed" }

Write-Host "[stage 4/8] Rebuilding forecasting data..."
& $CpuPython -u experiments\crowdpulse\build_forecasting_data.py `
    --predictions experiments\crowdpulse\artifacts\csrnet_all\predictions.csv
if ($LASTEXITCODE -ne 0) { throw "Forecast table generation failed" }

Write-Host "[stage 5/8] Evaluating persistence forecast..."
& $CpuPython -u experiments\crowdpulse\evaluate_persistence.py
Write-Host "[stage 6/8] Evaluating ARIMA and LightGBM forecasts..."
& $CpuPython -u experiments\crowdpulse\evaluate_arima.py
& $CpuPython -u experiments\crowdpulse\evaluate_lightgbm.py
Write-Host "[stage 7/8] Evaluating GRU forecast..."
& $CpuPython -u experiments\crowdpulse\evaluate_gru.py
Write-Host "[stage 8/8] Writing model comparison..."
& $CpuPython -u experiments\crowdpulse\compare_forecasting.py

Write-Host "GPU modelling pipeline completed successfully."
