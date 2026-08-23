from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
try:
    from docx import Document
    from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
except ImportError:
    Document = None


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments" / "crowdpulse" / "artifacts"
OUT = ROOT / "reports" / "crowdpulse_final"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

NAVY = "16324F"
TEAL = "168B8F"
PALE = "EAF4F4"
LIGHT = "F3F6F8"
MID = "62788A"
WHITE = "FFFFFF"
BLACK = "1C2630"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_inputs():
    required = {
        "checkpoint": ART / "csrnet_finetuned" / "best.pth",
        "count_summary": ART / "csrnet_all" / "summary.json",
        "predictions": ART / "csrnet_all" / "predictions.csv",
        "forecast_comparison": ART / "forecasting" / "model_comparison.csv",
        "risk_summary": ART / "risk" / "risk_summary.json",
        "counting_comparison": ART / "counting_model_comparison.csv",
    }
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required artifacts: " + ", ".join(missing))
    count = json.loads(required["count_summary"].read_text(encoding="utf-8"))
    risk = json.loads(required["risk_summary"].read_text(encoding="utf-8"))
    predictions = pd.read_csv(required["predictions"])
    forecast = pd.read_csv(required["forecast_comparison"])
    counting = pd.read_csv(required["counting_comparison"])
    assert len(predictions) == count["frames"] == 2000
    assert count["device"] == "cuda"
    assert predictions["frame_number"].is_monotonic_increasing
    assert not predictions.isna().any().any()
    return required, count, risk, predictions, forecast, counting


def make_figures(predictions, forecast, risk):
    if plt is None:
        raise RuntimeError("matplotlib is required for the figures phase")
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = ["#168B8F", "#4B6B88", "#D58A32", "#8896A4"]

    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(predictions.frame_number, predictions.ground_truth_count, lw=1.4, label="Ground truth", color="#16324F")
    ax.plot(predictions.frame_number, predictions.predicted_count, lw=1.1, alpha=.85, label="CSRNet prediction", color="#168B8F")
    ax.set(xlabel="Mall frame", ylabel="Crowd count", title="Fine-tuned CSRNet: prediction trace across all 2,000 frames")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "count_trace.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(forecast))
    width = .22
    for i, col in enumerate(["t_plus_1_mae", "t_plus_2_mae", "t_plus_3_mae"]):
        ax.bar(x + (i - 1) * width, forecast[col], width, label=f"T+{i+1}", color=colors[i])
    ax.set_xticks(x, forecast.model)
    ax.set(ylabel="MAE (lower is better)", title="Forecasting performance by prediction horizon")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "forecast_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    m = risk["metrics"]
    labels = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    values = [m["precision"], m["recall"], m["f1"], m["roc_auc"], m["pr_auc"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bars = ax.barh(labels, values, color=["#168B8F", "#4B6B88", "#168B8F", "#D58A32", "#D58A32"])
    ax.set_xlim(0, 1.05)
    ax.set(xlabel="Score", title="UCSD Ped2 risk-classifier test performance")
    ax.bar_label(bars, fmt="%.3f", padding=4)
    fig.tight_layout()
    fig.savefig(FIG / "risk_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def set_cell_fill(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=110, start=120, bottom=110, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, (head, width) in enumerate(zip(headers, widths)):
        cell = table.rows[0].cells[i]
        cell.width = Inches(width)
        cell.text = str(head)
        set_cell_fill(cell, NAVY)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor.from_string(WHITE)
            run.font.size = Pt(9)
    set_repeat_table_header(table.rows[0])
    for ridx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, (value, width) in enumerate(zip(row, widths)):
            cells[i].width = Inches(width)
            cells[i].text = str(value)
            set_cell_margins(cells[i])
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if ridx % 2:
                set_cell_fill(cells[i], LIGHT)
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(8.7)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor.from_string(MID)


def add_bullet(doc, text):
    p = doc.add_paragraph(text, style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    return p


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)


def build_doc(required, count, risk, predictions, forecast, counting):
    if Document is None:
        raise RuntimeError("python-docx is required for the document phase")
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(.8)
    sec.bottom_margin = Inches(.75)
    sec.left_margin = Inches(.9)
    sec.right_margin = Inches(.9)
    sec.header_distance = Inches(.35)
    sec.footer_distance = Inches(.35)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.2)
    normal.font.color.rgb = RGBColor.from_string(BLACK)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.08
    for name, size, color, before, after in [
        ("Heading 1", 18, NAVY, 14, 6), ("Heading 2", 13, TEAL, 10, 4), ("Heading 3", 11, NAVY, 8, 3)
    ]:
        st = styles[name]
        st.font.name = "Aptos Display"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True

    header = sec.header.paragraphs[0]
    header.text = "CROWDPULSE  |  FINAL TECHNICAL REPORT"
    header.runs[0].font.size = Pt(8)
    header.runs[0].font.bold = True
    header.runs[0].font.color.rgb = RGBColor.from_string(MID)
    add_page_number(sec.footer.paragraphs[0])

    # Editorial cover.
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(115)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("FINAL TECHNICAL REPORT")
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = RGBColor.from_string(TEAL)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("CrowdPulse")
    r.font.name = "Aptos Display"
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = RGBColor.from_string(NAVY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(30)
    r = p.add_run("GPU-Accelerated Crowd Counting, Short-Horizon Forecasting, and Risk Classification")
    r.font.size = Pt(15)
    r.font.color.rgb = RGBColor.from_string(MID)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(110)
    p.add_run("Mall Dataset + UCSD Ped2  |  Experimental implementation  |  August 2026").italic = True
    doc.add_page_break()

    doc.add_heading("Executive summary", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run("Outcome. ")
    r.bold = True
    p.add_run(
        "The repository now contains a reproducible experimental pipeline for crowd counting, forecasting, and abnormal-event risk scoring. "
        "Fine-tuned CSRNet was evaluated on all 2,000 Mall frames using CUDA and achieved MAE 1.205 and RMSE 1.638 at 3.96 FPS. "
        "ARIMA produced the lowest mean multi-horizon forecasting MAE (2.909), while GRU was strongest at T+1 (2.322 MAE). "
        "The UCSD Ped2 LightGBM risk classifier achieved F1 0.830 and ROC-AUC 0.945 on clip-separated test data."
    )
    add_table(doc, ["Component", "Selected model", "Primary evidence"], [
        ["Crowd counting", "Fine-tuned CSRNet", "MAE 1.205; RMSE 1.638; CUDA"],
        ["Overall forecasting", "ARIMA(2,1,1)", "Mean horizon MAE 2.909"],
        ["One-step forecasting", "GRU", "T+1 MAE 2.322"],
        ["Risk classification", "LightGBM", "F1 0.830; ROC-AUC 0.945"],
    ], [1.55, 1.85, 3.3])
    doc.add_heading("Scope and exclusions", level=2)
    add_bullet(doc, "Implemented: dataset preparation, chronological/clip-separated evaluation, counting baselines, CSRNet fine-tuning, forecasting benchmarks, risk features/classifier, and reproducible artifacts.")
    add_bullet(doc, "Excluded by instruction: dashboard integration (the original plan's step 7).")
    add_bullet(doc, "Not executed in the final run: P2PNet fine-tuning; the official ShanghaiTech Part A checkpoint remains a comparison baseline.")

    doc.add_heading("1. Problem definition", level=1)
    doc.add_paragraph(
        "CrowdPulse estimates crowd size from video frames, forecasts near-term crowd levels, and classifies abnormal-motion risk. "
        "The implementation separates these tasks so that model quality can be evaluated independently: density-regression for counting, time-series models for forecasting, and motion/appearance features for abnormality detection."
    )
    doc.add_heading("Objectives", level=2)
    for item in [
        "Measure counting accuracy and latency on a complete annotated sequence.",
        "Compare persistence, ARIMA, LightGBM, and GRU under chronological evaluation.",
        "Estimate safe, warning, and critical risk levels without mixing test clips across splits.",
        "Preserve models, predictions, metrics, and manifests for reproducibility.",
    ]:
        add_bullet(doc, item)

    doc.add_heading("2. Data and experimental design", level=1)
    doc.add_heading("Mall Dataset", level=2)
    doc.add_paragraph(
        "The Mall Dataset contains 2,000 surveillance frames and 62,315 annotated pedestrian heads. The repository uses a chronological 1,400/300/300 train/validation/test split to avoid random leakage across adjacent frames. "
        "For the final fine-tuned-model assessment, inference was also run over the complete 2,000-frame sequence to support forecasting-table reconstruction."
    )
    doc.add_heading("UCSD Ped2", level=2)
    doc.add_paragraph(
        "The abnormality pipeline extracts foreground occupancy, grid concentration, connected components, optical-flow statistics, intensity, edge density, and 144 spatial HOG features. "
        "Whole clips—not individual frames—are assigned to training, validation, and test sets. The final risk test contains 540 frames, including 338 anomalous frames."
    )
    add_table(doc, ["Dataset", "Purpose", "Evaluation discipline"], [
        ["Mall", "Counting and forecasting", "Chronological splits; full sequence for final inference"],
        ["UCSD Ped2", "Abnormal-event risk", "Deterministic whole-clip separation"],
    ], [1.2, 2.15, 3.35])

    doc.add_heading("3. Crowd-counting methodology", level=1)
    doc.add_paragraph(
        "CSRNet predicts a density map whose integral is the estimated crowd count. Mall point annotations are converted to density targets, and checkpoint selection uses validation MAE. "
        "Training ran on an NVIDIA GeForce RTX 3050 Laptop GPU with batch size 1. The selected checkpoint was saved as best.pth."
    )
    doc.add_heading("Baseline comparison", level=2)
    count_rows = [[r.model, r.checkpoint_domain, f"{r.mae:.3f}", f"{r.rmse:.3f}", f"{r.fps:.3f}"] for r in counting.itertuples()]
    add_table(doc, ["Model", "Checkpoint domain", "MAE", "RMSE", "FPS"], count_rows, [1.0, 2.5, .8, .8, .8])
    doc.add_paragraph(
        "The original repository CSRNet checkpoint outperformed the official cross-domain P2PNet checkpoint on the 300-frame Mall test split. Fine-tuning CSRNet on Mall subsequently reduced complete-sequence MAE to 1.205."
    )
    shape = doc.add_picture(str(FIG / "count_trace.png"), width=Inches(6.55))
    shape._inline.docPr.set("descr", "Line chart comparing Mall ground-truth counts and fine-tuned CSRNet predictions across 2,000 frames.")
    add_caption(doc, "Figure 1. Ground-truth and fine-tuned CSRNet counts across the complete Mall sequence.")

    doc.add_heading("4. Forecasting methodology and results", level=1)
    doc.add_paragraph(
        "Counts were aggregated into 200 chronological ten-frame intervals. Forecast features include count lags, rolling mean, rolling standard deviation, and count change. "
        "Models predict one, two, and three intervals ahead. MAE and RMSE are reported without shuffling the temporal order."
    )
    forecast_rows = [[r.model, f"{r.t_plus_1_mae:.3f}", f"{r.t_plus_2_mae:.3f}", f"{r.t_plus_3_mae:.3f}", f"{r.mean_horizon_mae:.3f}"] for r in forecast.itertuples()]
    add_table(doc, ["Model", "T+1 MAE", "T+2 MAE", "T+3 MAE", "Mean MAE"], forecast_rows, [1.35, 1.15, 1.15, 1.15, 1.15])
    shape = doc.add_picture(str(FIG / "forecast_comparison.png"), width=Inches(6.3))
    shape._inline.docPr.set("descr", "Grouped bar chart comparing ARIMA, GRU, LightGBM, and persistence MAE at three forecast horizons.")
    add_caption(doc, "Figure 2. Forecast MAE by model and horizon; lower values are better.")
    doc.add_paragraph(
        "ARIMA is selected for balanced multi-horizon forecasting because it has the lowest mean horizon MAE and RMSE. GRU is a defensible alternative when the application prioritizes the immediate next interval. "
        "LightGBM did not outperform the statistical baseline on this short 200-interval series."
    )

    doc.add_heading("5. Risk-classification methodology and results", level=1)
    m = risk["metrics"]
    doc.add_paragraph(
        "A LightGBM classifier combines foreground, motion, texture, and spatial-gradient features. Thresholds were derived only from validation data: safe below 0.8135, warning from 0.8135 to below 0.8991, and critical at or above 0.8991."
    )
    add_table(doc, ["Metric", "Value", "Interpretation"], [
        ["Precision", f"{m['precision']:.3f}", "Most raised anomaly alerts were correct"],
        ["Recall", f"{m['recall']:.3f}", "Approximately three quarters of anomalous frames detected"],
        ["F1", f"{m['f1']:.3f}", "Balanced precision-recall performance"],
        ["ROC-AUC", f"{m['roc_auc']:.3f}", "Strong ranking separation"],
        ["False-alarm rate", f"{m['false_alarm_rate']:.3f}", "17 false positives among 202 normal test frames"],
        ["Segment detection", f"{m['detected_segments']}/{m['anomaly_segments']}", "All test anomaly segments detected"],
    ], [1.35, 1.0, 4.35])
    shape = doc.add_picture(str(FIG / "risk_metrics.png"), width=Inches(6.15))
    shape._inline.docPr.set("descr", "Horizontal bar chart of UCSD Ped2 risk-classifier precision, recall, F1, ROC-AUC, and PR-AUC.")
    add_caption(doc, "Figure 3. Frame-level risk-classifier metrics on the held-out UCSD Ped2 clips.")

    doc.add_heading("6. Engineering implementation", level=1)
    doc.add_paragraph(
        "The implementation adds dataset preparation, counting evaluation and fine-tuning, forecasting construction/evaluation, risk-feature extraction, model comparison, GPU diagnostics, and a Windows pipeline launcher. "
        "Canonical Kafka topic and HDFS-path defaults were aligned across configuration and producer/consumer code. Infrastructure bootstrap was prepared but requires a running Docker Desktop daemon."
    )
    add_table(doc, ["Artifact group", "Contents"], [
        ["csrnet_finetuned", "Best and latest CSRNet checkpoints"],
        ["csrnet_all", "2,000 frame predictions and CUDA performance summary"],
        ["forecasting", "Sequence table, model metrics, trained forecast models, comparison CSV"],
        ["risk", "Features, classifier outputs, thresholds, test metrics"],
        ["mall / p2pnet_mall", "Manifests, splits, and P2PNet point-list preparation"],
    ], [1.65, 5.05])

    doc.add_heading("7. Limitations and responsible interpretation", level=1)
    for item in [
        "The Mall Dataset represents a single indoor surveillance scene; cross-camera generalization is not established.",
        "The complete-sequence counting metrics include frames used during fine-tuning and therefore describe operational fit, not an untouched generalization estimate. The 300-frame chronological test comparison remains the cleaner baseline comparison.",
        "Only 200 aggregated forecasting intervals are available, favoring compact statistical models and limiting deep-model certainty.",
        "UCSD Ped2 abnormalities are scene-specific; risk scores must be recalibrated before deployment in another camera or environment.",
        "P2PNet was evaluated using a cross-domain checkpoint but was not fine-tuned in the final GPU run.",
        "The reported pipeline is research-oriented and should not be used as the sole basis for safety-critical decisions.",
    ]:
        add_bullet(doc, item)

    doc.add_heading("8. Conclusions and recommended next actions", level=1)
    doc.add_paragraph(
        "The completed work establishes CSRNet as the preferred Mall counting model, ARIMA as the most reliable overall short-horizon forecaster, GRU as the strongest T+1 model, and LightGBM as a strong UCSD Ped2 risk classifier. "
        "The core experimental objective is complete and the saved artifacts are sufficient for reproducibility and demonstration."
    )
    for item in [
        "Freeze and back up the artifacts directory and best CSRNet checkpoint.",
        "Use the untouched 300-frame Mall test results when discussing generalization; label the 2,000-frame result as complete-sequence operational evaluation.",
        "If more experimental time is approved, fine-tune P2PNet with early stopping and compare it on the same chronological test split.",
        "Before any real deployment, validate on a new camera and recalibrate counting and risk thresholds.",
    ]:
        add_bullet(doc, item)

    doc.add_heading("Appendix A. Artifact verification", level=1)
    verification_rows = []
    for key, path in required.items():
        verification_rows.append([key, str(path.relative_to(ROOT)), f"{path.stat().st_size / (1024*1024):.2f} MB", sha256(path)[:12]])
    add_table(doc, ["Artifact", "Repository path", "Size", "SHA-256 prefix"], verification_rows, [1.15, 3.75, .8, 1.0])
    doc.add_paragraph(
        "Verification checks passed: all required files exist; predictions contain 2,000 chronological, non-null rows; the counting summary reports CUDA execution; and saved forecasting/risk metrics parse successfully."
    )

    doc.add_heading("Appendix B. References", level=1)
    refs = [
        "Chen, K. et al. (2012). Feature Mining for Localised Crowd Counting. British Machine Vision Conference. (Mall Dataset)",
        "Li, Y., Zhang, X., and Chen, D. (2018). CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes. CVPR.",
        "Song, Q. et al. (2021). Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework. ICCV. (P2PNet)",
        "Mahadevan, V. et al. (2010). Anomaly Detection in Crowded Scenes. CVPR. (UCSD Anomaly Detection Dataset)",
    ]
    for ref in refs:
        add_bullet(doc, ref)

    path = OUT / "CrowdPulse_Final_Technical_Report.docx"
    doc.save(path)
    return path


def write_verification(required, count, risk, predictions, forecast):
    data = {
        "status": "passed",
        "checks": {
            "required_artifacts_present": True,
            "prediction_rows": int(len(predictions)),
            "chronological_predictions": bool(predictions.frame_number.is_monotonic_increasing),
            "null_prediction_cells": int(predictions.isna().sum().sum()),
            "cuda_recorded": count["device"] == "cuda",
            "forecast_models": forecast.model.tolist(),
            "risk_test_frames": risk["test_frames"],
        },
        "artifacts": {k: {"path": str(v.relative_to(ROOT)), "bytes": v.stat().st_size, "sha256": sha256(v)} for k, v in required.items()},
    }
    (OUT / "artifact_verification.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["figures", "document", "all"], default="all")
    args = parser.parse_args()
    required, count, risk, predictions, forecast, counting = load_inputs()
    if args.phase in {"figures", "all"}:
        make_figures(predictions, forecast, risk)
        print(FIG)
    if args.phase in {"document", "all"}:
        write_verification(required, count, risk, predictions, forecast)
        path = build_doc(required, count, risk, predictions, forecast, counting)
        print(path)


if __name__ == "__main__":
    main()
