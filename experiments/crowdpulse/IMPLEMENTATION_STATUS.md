# CrowdPulse implementation status

## Completed and executed

- Official Mall Dataset downloaded and verified (2,000 frames, 62,315 points).
- Leakage-safe Mall train/validation/test manifests generated.
- Existing CSRNet evaluated on 300 held-out frames: MAE 4.0767, RMSE 4.9702.
- Official P2PNet checkpoint evaluated on the same frames: MAE 6.7467, RMSE 7.5525.
- CSRNet selected as the current counting model on accuracy.
- Persistence, ARIMA, LightGBM and GRU forecasting experiments executed.
- LightGBM selected on mean multi-horizon MAE (2.8129).
- UCSD Ped2 motion, occupancy, HOG and appearance features extracted for 4,560 frames.
- Risk classifier trained with whole-clip splits and validation-tuned thresholds.
- Held-out risk results: ROC-AUC 0.9448, F1 0.8303, recall 0.7456,
  false-alarm rate 0.0842, mean detection delay 3.33 frames.
- Kafka topics and HDFS paths standardized throughout the maintained pipeline.
- Docker Compose configuration validated.

## Host execution prepared

`run_gpu_pipeline.ps1` verifies CUDA and performs:

1. CSRNet Mall fine-tuning.
2. P2PNet Mall fine-tuning from the official checkpoint.
3. Complete 2,000-frame CSRNet inference.
4. Forecast dataset regeneration from model-produced counts.
5. Forecast model retraining and comparison.

Codex could identify the host CUDA build (`torch 2.6.0+cu124`) but Windows GPU
device access is not exposed to the sandbox. Run the script from a normal host
PowerShell terminal.

`bootstrap_infrastructure.ps1` starts the validated Docker services and creates
the canonical HDFS hierarchy. Docker Desktop must be running on the host first.

## Intentionally excluded

Dashboard integration was not performed, as explicitly requested.

