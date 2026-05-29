"""
HateMM Evaluation Script
=========================

Comprehensive evaluation of the trained HateMM model:

    - Computes AUROC, F1 (macro + weighted), Precision, Recall, Accuracy
    - Generates and saves ROC curve, PR curve, and Confusion Matrix as PNGs
    - Missing-modality ablation: evaluates with each modality missing
    - Modality importance report from averaged MGA gate weights

Usage:
    python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import create_dataloaders
from models.hatemm import HateMMModel

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with timestamp and level.

    Args:
        level: Logging level.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Parsed configuration dict.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.info("Configuration loaded from %s", config_path)
    return config


def load_model(
    config: Dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> HateMMModel:
    """Load the HateMMModel from a checkpoint.

    Args:
        config: Configuration dict.
        checkpoint_path: Path to the .pt checkpoint file.
        device: Target device.

    Returns:
        The loaded HateMMModel in eval mode.
    """
    model = HateMMModel(
        num_classes=config["model"]["num_classes"],
        hidden_dim=config["model"]["hidden_dim"],
        transformer_layers=config["model"]["transformer_layers"],
        transformer_heads=config["model"]["transformer_heads"],
        feedforward_dim=config["model"]["feedforward_dim"],
        dropout=config["model"]["dropout"],
        classifier_dropout_1=config["model"]["classifier_dropout_1"],
        classifier_dropout_2=config["model"]["classifier_dropout_2"],
        freeze_encoder_layers=config["model"]["freeze_encoder_layers"],
        use_gradient_checkpointing=False,
    )

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    logger.info(
        "Model loaded from %s (phase=%s, epoch=%d, val_auroc=%.4f)",
        checkpoint_path,
        checkpoint.get("phase", "unknown"),
        checkpoint.get("epoch", -1),
        checkpoint.get("val_auroc", -1),
    )
    return model


def run_inference(
    model: HateMMModel,
    data_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    force_image_mask: bool = False,
    force_text_mask: bool = False,
    force_ocr_mask: bool = False,
) -> Tuple[
    List[int], List[float], List[int], List[np.ndarray]
]:
    """Run inference on a DataLoader and collect predictions.

    Args:
        model: The HateMMModel in eval mode.
        data_loader: DataLoader to evaluate on.
        config: Configuration dict.
        device: CUDA/CPU device.
        force_image_mask: If True, zero out all images and set image_mask=True.
        force_text_mask: If True, zero out all text and set text_mask=True.
        force_ocr_mask: If True, zero out all OCR and set ocr_mask=True.

    Returns:
        Tuple of (all_labels, all_probs, all_preds, all_gate_weights).
    """
    use_fp16 = config["training"]["fp16"]
    num_classes = config["model"]["num_classes"]

    all_labels: List[int] = []
    all_probs: List[float] = []
    all_preds: List[int] = []
    all_gate_weights: List[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            ocr_input_ids = batch["ocr_input_ids"].to(device, non_blocking=True)
            ocr_attention_mask = batch["ocr_attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            image_mask = batch["image_mask"].to(device, non_blocking=True)
            text_mask = batch["text_mask"].to(device, non_blocking=True)
            ocr_mask = batch["ocr_mask"].to(device, non_blocking=True)

            batch_size = images.size(0)

            # Force modality masking for ablation
            if force_image_mask:
                images = torch.zeros_like(images)
                image_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            if force_text_mask:
                input_ids = torch.zeros_like(input_ids)
                attention_mask = torch.zeros_like(attention_mask)
                text_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            if force_ocr_mask:
                ocr_input_ids = torch.zeros_like(ocr_input_ids)
                ocr_attention_mask = torch.zeros_like(ocr_attention_mask)
                ocr_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

            with autocast("cuda", enabled=use_fp16):
                outputs = model(
                    image=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    ocr_input_ids=ocr_input_ids,
                    ocr_attention_mask=ocr_attention_mask,
                    image_mask=image_mask,
                    text_mask=text_mask,
                    ocr_mask=ocr_mask,
                )

            logits = outputs["logits"]
            gate_weights = outputs["gate_weights"]

            if num_classes == 2:
                probs = torch.sigmoid(logits[:, 1])
            else:
                probs = F.softmax(logits, dim=-1)[:, 1]

            preds = (probs > 0.5).long()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_gate_weights.append(gate_weights.cpu().numpy())

    return all_labels, all_probs, all_preds, all_gate_weights


def compute_metrics(
    labels: List[int],
    probs: List[float],
    preds: List[int],
) -> Dict[str, float]:
    """Compute classification metrics.

    Args:
        labels: Ground truth labels.
        probs: Predicted probabilities.
        preds: Predicted class labels.

    Returns:
        Dict with AUROC, F1 (macro/weighted), Precision, Recall, Accuracy.
    """
    metrics: Dict[str, float] = {}

    try:
        metrics["auroc"] = roc_auc_score(labels, probs)
    except ValueError:
        logger.warning("AUROC computation failed.")
        metrics["auroc"] = 0.0

    metrics["f1_macro"] = f1_score(labels, preds, average="macro", zero_division=0)
    metrics["f1_weighted"] = f1_score(labels, preds, average="weighted", zero_division=0)
    metrics["precision"] = precision_score(labels, preds, average="macro", zero_division=0)
    metrics["recall"] = recall_score(labels, preds, average="macro", zero_division=0)
    metrics["accuracy"] = accuracy_score(labels, preds)

    return metrics


def plot_roc_curve(
    labels: List[int],
    probs: List[float],
    save_path: Path,
) -> None:
    """Plot and save the ROC curve.

    Args:
        labels: Ground truth labels.
        probs: Predicted probabilities.
        save_path: Path to save the PNG plot.
    """
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="#2196F3", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#9E9E9E", lw=1, linestyle="--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve — HateMM", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("ROC curve saved to %s", save_path)


def plot_pr_curve(
    labels: List[int],
    probs: List[float],
    save_path: Path,
) -> None:
    """Plot and save the Precision-Recall curve.

    Args:
        labels: Ground truth labels.
        probs: Predicted probabilities.
        save_path: Path to save the PNG plot.
    """
    precision, recall, _ = precision_recall_curve(labels, probs)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color="#4CAF50", lw=2, label=f"PR curve (AUC = {pr_auc:.4f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve — HateMM", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Precision-Recall curve saved to %s", save_path)


def plot_confusion_matrix(
    labels: List[int],
    preds: List[int],
    save_path: Path,
) -> None:
    """Plot and save the confusion matrix.

    Args:
        labels: Ground truth labels.
        preds: Predicted class labels.
        save_path: Path to save the PNG plot.
    """
    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Hateful", "Hateful"],
        yticklabels=["Not Hateful", "Hateful"],
        linewidths=0.5,
    )
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("Actual", fontsize=12)
    plt.title("Confusion Matrix — HateMM", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Confusion matrix saved to %s", save_path)


def missing_modality_evaluation(
    model: HateMMModel,
    test_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate model with each modality systematically missing.

    Runs evaluation 4 times:
        1. All modalities present
        2. Image missing
        3. Text missing
        4. OCR missing

    Args:
        model: The HateMMModel in eval mode.
        test_loader: Test DataLoader.
        config: Configuration dict.
        device: CUDA/CPU device.

    Returns:
        Dict mapping condition name to metrics dict.
    """
    conditions = {
        "all_modalities": {"force_image_mask": False, "force_text_mask": False, "force_ocr_mask": False},
        "image_missing": {"force_image_mask": True, "force_text_mask": False, "force_ocr_mask": False},
        "text_missing": {"force_image_mask": False, "force_text_mask": True, "force_ocr_mask": False},
        "ocr_missing": {"force_image_mask": False, "force_text_mask": False, "force_ocr_mask": True},
    }

    results: Dict[str, Dict[str, float]] = {}

    for condition_name, mask_kwargs in conditions.items():
        logger.info("Evaluating condition: %s", condition_name)
        labels, probs, preds, _ = run_inference(
            model, test_loader, config, device, **mask_kwargs
        )
        metrics = compute_metrics(labels, probs, preds)
        results[condition_name] = metrics
        logger.info("  %s — AUROC: %.4f, F1: %.4f", condition_name, metrics["auroc"], metrics["f1_macro"])

    return results


def print_modality_comparison_table(
    results: Dict[str, Dict[str, float]],
) -> str:
    """Print a comparison table showing AUROC drop per missing modality.

    Args:
        results: Dict from missing_modality_evaluation.

    Returns:
        Formatted table string.
    """
    baseline_auroc = results["all_modalities"]["auroc"]

    header = f"{'Condition':<20} {'AUROC':<10} {'AUROC Drop':<12} {'F1 (macro)':<12} {'Accuracy':<10}"
    divider = "-" * len(header)

    lines = [
        "",
        "=" * len(header),
        "MISSING MODALITY ABLATION RESULTS",
        "=" * len(header),
        header,
        divider,
    ]

    for condition, metrics in results.items():
        auroc_drop = baseline_auroc - metrics["auroc"]
        drop_str = f"{auroc_drop:+.4f}" if condition != "all_modalities" else "—"
        lines.append(
            f"{condition:<20} {metrics['auroc']:<10.4f} {drop_str:<12} "
            f"{metrics['f1_macro']:<12.4f} {metrics['accuracy']:<10.4f}"
        )

    lines.append(divider)

    table = "\n".join(lines)
    logger.info(table)
    return table


def modality_importance_report(
    gate_weights_list: List[np.ndarray],
) -> Dict[str, float]:
    """Compute average MGA gate weights across the test set.

    Args:
        gate_weights_list: List of gate weight arrays from run_inference.

    Returns:
        Dict mapping modality name to average weight.
    """
    all_weights = np.concatenate(gate_weights_list, axis=0)  # (N, 3)
    avg_weights = all_weights.mean(axis=0)

    modality_names = ["Image", "Text", "OCR"]
    importance: Dict[str, float] = {}

    logger.info("")
    logger.info("=" * 40)
    logger.info("MODALITY IMPORTANCE REPORT")
    logger.info("=" * 40)

    for name, weight in zip(modality_names, avg_weights):
        importance[name] = float(weight)
        bar = "█" * int(weight * 40)
        logger.info("  %s: %.4f %s", name.ljust(8), weight, bar)

    # Find the most important modality
    most_important = max(importance, key=importance.get)  # type: ignore[arg-type]
    logger.info("")
    logger.info("  Most important modality: %s (%.4f)", most_important, importance[most_important])
    logger.info("=" * 40)

    return importance


def main() -> None:
    """Main evaluation entry point.

    Loads the best model checkpoint, evaluates on the test set,
    generates plots, runs missing-modality ablation, and prints
    the modality importance report.
    """
    parser = argparse.ArgumentParser(
        description="HateMM Evaluation Pipeline",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (default: checkpoints/best_model.pt)",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(Path(args.config))

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Paths
    results_dir = Path(config["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(
        args.checkpoint or Path(config["paths"]["checkpoint_dir"]) / "best_model.pt"
    )

    # Load model
    model = load_model(config, checkpoint_path, device)

    # Create dataloaders (we only need test)
    _, _, test_loader = create_dataloaders(config)
    logger.info("Test set: %d batches", len(test_loader))

    # ---- Full evaluation ----
    logger.info("")
    logger.info("=" * 60)
    logger.info("FULL TEST SET EVALUATION")
    logger.info("=" * 60)

    labels, probs, preds, gate_weights = run_inference(
        model, test_loader, config, device
    )

    metrics = compute_metrics(labels, probs, preds)

    logger.info("")
    logger.info("RESULTS:")
    logger.info("  AUROC:          %.4f", metrics["auroc"])
    logger.info("  F1 (macro):     %.4f", metrics["f1_macro"])
    logger.info("  F1 (weighted):  %.4f", metrics["f1_weighted"])
    logger.info("  Precision:      %.4f", metrics["precision"])
    logger.info("  Recall:         %.4f", metrics["recall"])
    logger.info("  Accuracy:       %.4f", metrics["accuracy"])

    # Save metrics to JSON
    metrics_path = results_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to %s", metrics_path)

    # Classification report
    report = classification_report(
        labels, preds,
        target_names=["Not Hateful", "Hateful"],
        zero_division=0,
    )
    logger.info("\nClassification Report:\n%s", report)

    report_path = results_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # ---- Plots ----
    try:
        plot_roc_curve(labels, probs, results_dir / "roc_curve.png")
        plot_pr_curve(labels, probs, results_dir / "pr_curve.png")
        plot_confusion_matrix(labels, preds, results_dir / "confusion_matrix.png")
    except Exception:
        logger.error("Plot generation failed:\n%s", traceback.format_exc())

    # ---- Missing modality ablation ----
    try:
        ablation_results = missing_modality_evaluation(
            model, test_loader, config, device
        )
        table = print_modality_comparison_table(ablation_results)

        ablation_path = results_dir / "ablation_results.json"
        with open(ablation_path, "w", encoding="utf-8") as f:
            json.dump(ablation_results, f, indent=2)
        logger.info("Ablation results saved to %s", ablation_path)

        table_path = results_dir / "ablation_table.txt"
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(table)
    except Exception:
        logger.error(
            "Missing modality evaluation failed:\n%s",
            traceback.format_exc(),
        )

    # ---- Modality importance report ----
    try:
        importance = modality_importance_report(gate_weights)
        importance_path = results_dir / "modality_importance.json"
        with open(importance_path, "w", encoding="utf-8") as f:
            json.dump(importance, f, indent=2)
    except Exception:
        logger.error(
            "Modality importance report failed:\n%s",
            traceback.format_exc(),
        )

    logger.info("")
    logger.info("Evaluation complete. All results saved to %s", results_dir)


if __name__ == "__main__":
    main()
