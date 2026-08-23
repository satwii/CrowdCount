"""Train and evaluate a leakage-safe LightGBM UCSD Ped2 risk classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


BASE = Path(__file__).resolve().parent
FEATURES = [
    "foreground_occupancy",
    "grid_max_occupancy",
    "grid_occupancy_variance",
    "significant_components",
    "flow_mean",
    "flow_std",
    "flow_p95",
    "flow_direction_variance",
    "intensity_mean",
    "intensity_std",
    "edge_density",
]


def constrained_threshold(
    truth: np.ndarray, probability: np.ndarray, max_false_alarm_rate: float = 0.10
) -> tuple[float, dict[str, float]]:
    candidates = np.unique(np.r_[np.linspace(0.05, 0.95, 181), probability])
    evaluated = []
    for threshold in candidates:
        predicted = probability >= threshold
        tn, fp, _, _ = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        false_alarm = float(fp / (fp + tn)) if fp + tn else 0.0
        evaluated.append(
            (
                float(threshold),
                float(f1_score(truth, predicted, zero_division=0)),
                float(recall_score(truth, predicted, zero_division=0)),
                false_alarm,
            )
        )
    feasible = [item for item in evaluated if item[3] <= max_false_alarm_rate]
    selected = max(feasible, key=lambda item: (item[1], item[2], -item[3])) if feasible else min(
        evaluated, key=lambda item: (item[3], -item[1])
    )
    return selected[0], {
        "validation_f1": selected[1],
        "validation_recall": selected[2],
        "validation_false_alarm_rate": selected[3],
        "max_allowed_validation_false_alarm_rate": max_false_alarm_rate,
    }


def segment_delays(data: pd.DataFrame, detected: np.ndarray) -> dict[str, object]:
    delays: list[int] = []
    missed = 0
    offset = 0
    for _, clip in data.groupby("clip", sort=False):
        labels = clip["label"].to_numpy(dtype=int)
        clip_detected = detected[offset : offset + len(clip)]
        offset += len(clip)
        starts = np.flatnonzero((labels == 1) & (np.r_[0, labels[:-1]] == 0))
        for start in starts:
            ends = np.flatnonzero(labels[start:] == 0)
            end = start + int(ends[0]) if len(ends) else len(labels)
            hits = np.flatnonzero(clip_detected[start:end])
            if len(hits):
                delays.append(int(hits[0]))
            else:
                missed += 1
    return {
        "anomaly_segments": len(delays) + missed,
        "detected_segments": len(delays),
        "missed_segments": missed,
        "mean_detection_delay_frames": float(np.mean(delays)) if delays else None,
        "median_detection_delay_frames": float(np.median(delays)) if delays else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features", type=Path, default=BASE / "artifacts" / "risk" / "ucsd_features.csv"
    )
    parser.add_argument("--output", type=Path, default=BASE / "artifacts" / "risk")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.features).sort_values(["clip", "frame_number"])
    model_features = FEATURES + sorted(column for column in data.columns if column.startswith("hog_"))
    train = data[data["split"] == "train"]
    validation = data[data["split"] == "validation"]
    test = data[data["split"] == "test"]

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=20,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        train[model_features],
        train["label"],
        eval_set=[(validation[model_features], validation["label"])],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    validation_probability = model.predict_proba(validation[model_features])[:, 1]
    critical_threshold, threshold_validation = constrained_threshold(
        validation["label"].to_numpy(), validation_probability
    )
    normal_validation = validation_probability[validation["label"].to_numpy() == 0]
    # WARNING is an uncertainty band, not a third supervised class. Its lower
    # boundary is the validation-normal 75th percentile; CRITICAL remains the
    # binary abnormal decision tuned under the stricter false-alarm constraint.
    warning_threshold = float(np.percentile(normal_validation, 75))
    warning_threshold = min(warning_threshold, critical_threshold - 1e-6)

    probability = model.predict_proba(test[model_features])[:, 1]
    predicted = probability >= critical_threshold
    truth = test["label"].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    metrics = {
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probability)),
        "pr_auc": float(average_precision_score(truth, probability)),
        "false_alarm_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    metrics.update(segment_delays(test, predicted))
    risk_level = np.where(
        probability >= critical_threshold,
        "CRITICAL",
        np.where(probability >= warning_threshold, "WARNING", "SAFE"),
    )
    results = test[["frame_id", "clip", "frame_number", "label"]].copy()
    results["anomaly_probability"] = probability
    results["risk_level"] = risk_level
    results.to_csv(args.output / "test_predictions.csv", index=False)

    feature_importance = pd.DataFrame(
        {"feature": model_features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(args.output / "feature_importance.csv", index=False)
    summary = {
        "model": "LightGBM UCSD Ped2 abnormality classifier",
        "best_iteration": int(model.best_iteration_),
        "features": model_features,
        "thresholds": {
            "safe_below": warning_threshold,
            "warning_below": critical_threshold,
            "critical_at_or_above": critical_threshold,
            "method": "normal validation p75 for warning; best validation F1 subject to <=10% false alarms for critical",
            "validation": threshold_validation,
        },
        "test_frames": len(test),
        "metrics": metrics,
    }
    joblib.dump(model, args.output / "risk_classifier.joblib")
    (args.output / "risk_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
