# CrowdPulse validated experiments

This experiment layer keeps model evaluation separate from the legacy streaming
demo. It uses the Mall Dataset for supervised crowd counting and chronological
forecasting, while UCSD Ped2 remains reserved for anomaly detection.

## Dataset

The Mall Dataset is stored at `dataset/mall_dataset`. It contains 2,000
sequential frames and exhaustive head-point annotations. Its license permits
research use only; see the dataset's bundled `readme.txt` and official page.

The split is deliberately chronological to prevent adjacent-frame leakage:

- train: frames 1-1400 (70%)
- validation: frames 1401-1700 (15%)
- test: frames 1701-2000 (15%)

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r experiments\crowdpulse\requirements.txt
```

## 1. Export annotations and splits

```powershell
.\.venv\Scripts\python experiments\crowdpulse\prepare_mall.py
```

Outputs are written to `experiments/crowdpulse/artifacts/mall`:

- `annotations.csv`: one row per head point
- `frames.csv`: one row per frame with count and split
- `dataset_summary.json`: integrity checks and count statistics

## 2. Evaluate the existing CSRNet checkpoint

```powershell
.\.venv\Scripts\python experiments\crowdpulse\evaluate_csrnet.py
```

This evaluates only the held-out test section and writes per-frame predictions,
MAE, RMSE, latency, p95 latency, FPS, parameter count, and model size. The
existing checkpoint is treated as a pretrained baseline, not as a model trained
on Mall.

## 3. Create the forecasting table

Ground-truth baseline:

```powershell
.\.venv\Scripts\python experiments\crowdpulse\build_forecasting_data.py
```

After CSRNet evaluation, predicted counts can be included with:

```powershell
.\.venv\Scripts\python experiments\crowdpulse\evaluate_csrnet.py --split all --output experiments\crowdpulse\artifacts\csrnet_all
.\.venv\Scripts\python experiments\crowdpulse\build_forecasting_data.py --predictions experiments\crowdpulse\artifacts\csrnet_all\predictions.csv
```

Do not report metrics from the `all` run as test performance; it exists only to
produce a complete chronological model-output sequence.

The default aggregation interval is 10 frames. The output contains lagged and
rolling features and T+1/T+2/T+3 targets.

## 4. Run the persistence baseline

```powershell
.\.venv\Scripts\python experiments\crowdpulse\evaluate_persistence.py
```

Every later forecasting model must beat this chronological baseline.

## 5. Prepare Mall for the official P2PNet code

The official implementation is vendored under `third_party/p2pnet` and retains
its original license. Convert the shared Mall split into its point-text format:

```powershell
.\.venv\Scripts\python experiments\crowdpulse\prepare_p2pnet.py
```

This creates separate train, validation and untouched test lists. Compatibility
aliases connect only train and validation to the official training loader, so
the held-out test frames cannot be used for model selection accidentally.

## 6. Forecasting model comparison

```powershell
.\.venv\Scripts\python experiments\crowdpulse\evaluate_arima.py
.\.venv\Scripts\python experiments\crowdpulse\evaluate_lightgbm.py
.\.venv\Scripts\python experiments\crowdpulse\evaluate_gru.py
```

ARIMA uses expanding history without refitting on the test set. LightGBM trains
one direct regressor per horizon. GRU consumes the previous 12 aggregated crowd
states and predicts all three horizons jointly. All preprocessing is fitted on
training data only.

## 7. UCSD Ped2 abnormal-risk experiment

```powershell
.\.venv\Scripts\python experiments\crowdpulse\extract_ucsd_risk_features.py
.\.venv\Scripts\python experiments\crowdpulse\train_risk_classifier.py
```

The split is performed by complete clips. Spatial HOG, foreground occupancy,
grid concentration, connected components, edge statistics and optical-flow
features feed a LightGBM classifier. The CRITICAL threshold maximizes validation
F1 subject to at most 10% validation false alarms. WARNING is an uncertainty
band beginning at the 75th percentile of validation-normal probabilities.

## 8. Host GPU execution

Codex may not be able to see a Windows host GPU even when CUDA is installed.
From a normal PowerShell terminal, run:

```powershell
.\experiments\crowdpulse\run_gpu_pipeline.ps1
```

This verifies CUDA, fine-tunes CSRNet and P2PNet, generates counts for all 2,000
Mall frames, and rebuilds all forecasting comparisons. Use `-SkipTraining` to
run full inference with existing weights.

Dashboard integration is intentionally excluded.

## 9. Big-data infrastructure

After Docker Desktop is running:

```powershell
.\scripts\bootstrap_infrastructure.ps1
```

The canonical topics are `crowd-frames` and `crowd-metrics`; canonical storage
is under `/user/crowd_project` in HDFS. Copy `.env.example` to `.env` when local
overrides are needed.
