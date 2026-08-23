# CrowdPulse / CrowdCount

GPU-accelerated crowd counting, short-horizon forecasting, and abnormal-event risk classification.

## Final results

| Task | Selected model | Result |
|---|---|---|
| Crowd counting | Fine-tuned CSRNet | MAE 1.205, RMSE 1.638, 3.96 FPS on 2,000 Mall frames (CUDA) |
| Overall forecasting | ARIMA(2,1,1) | Mean multi-horizon MAE 2.909 |
| One-step forecasting | GRU | T+1 MAE 2.322 |
| Risk classification | LightGBM | F1 0.830, ROC-AUC 0.945 on clip-separated UCSD Ped2 test data |

The 2,000-frame CSRNet result is a complete-sequence operational evaluation and includes frames used in fine-tuning. Use the chronological 300-frame test comparison in `experiments/crowdpulse/artifacts/counting_model_comparison.csv` when discussing held-out generalization.

## Repository layout

- `experiments/crowdpulse/`: dataset preparation, evaluation, training, forecasting, risk classification, and GPU launchers.
- `workspace/`: original CSRNet application code.
- `third_party/p2pnet/`: vendored P2PNet source and compatibility patches; upstream license retained.
- `ucsd-pipeline/`: streaming/Scala components and supporting Python scripts.
- `scripts/`: infrastructure bootstrap scripts.
- `reports/crowdpulse_final/`: final technical report and figures.
- `experiments/crowdpulse/artifacts/`: lightweight final metrics and predictions committed for reproducibility.

## Data and checkpoints

Datasets, virtual environments, and model checkpoints are intentionally excluded from Git. Place them locally as follows:

- Mall Dataset: `dataset/mall_dataset/`
- UCSD Ped2: `UCSD_Anomaly_Dataset (1)/UCSD_Anomaly_Dataset.v1p2/UCSDped2/`
- CSRNet base checkpoint: `workspace/CSRNet.pth`
- P2PNet checkpoint: `third_party/p2pnet/weights/SHTechA.pth`

The preparation scripts regenerate manifests and derived artifacts from these sources.

## GPU pipeline

From Command Prompt:

```bat
experiments\crowdpulse\run_gpu_pipeline.bat
```

For a short validation run:

```bat
experiments\crowdpulse\run_gpu_pipeline.bat -CsrEpochs 1 -P2pEpochs 1
```

To use an existing fine-tuned CSRNet checkpoint and run inference/forecasting only:

```bat
experiments\crowdpulse\run_gpu_pipeline.bat -SkipTraining
```

Run `nvidia-smi -l 2` in a second terminal to monitor GPU utilization.

## Report

The final report is available at `reports/crowdpulse_final/CrowdPulse_Final_Technical_Report.docx`.

## Scope note

Dashboard integration was intentionally excluded. P2PNet was evaluated with its official ShanghaiTech Part A checkpoint but was not fine-tuned in the final GPU run.

## Dataset licensing

The Mall Dataset and UCSD anomaly datasets are research datasets and are not redistributed in this repository. Obtain them from their official sources and follow their respective terms.
