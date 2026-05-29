"""
HateMM Training Script
=======================

Three-phase training pipeline for the multimodal harmful content classifier:

    Phase 1 — Contrastive Pretraining (InfoNCE / NT-Xent)
        Aligns vision and text projections using image-caption pairs.

    Phase 2 — Full Fine-tuning
        All components active with Focal loss + modality entropy regulariser.
        Missing-modality augmentation and early stopping on val AUROC.

    Phase 3 — Hard Negative Mining
        Re-trains on low-confidence samples from Phase 2 best checkpoint.

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --dry-run
    python train.py --config config.yaml --resume
    python train.py --config config.yaml --phase3-only
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from torch.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import create_dataloaders, hatemm_collate_fn
from models.hatemm import HateMMModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.info("Configuration loaded from %s", config_path)
    return config


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    phase: str,
    val_auroc: float,
    config: Dict[str, Any],
    checkpoint_dir: Path,
    filename: str = "best_model.pt",
) -> Path:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / filename

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "phase": phase,
        "val_auroc": val_auroc,
        "config": config,
    }

    torch.save(checkpoint, path)
    logger.info(
        "Checkpoint saved: %s (phase=%s, epoch=%d, val_auroc=%.4f)",
        path, phase, epoch, val_auroc,
    )

    config_save_path = checkpoint_dir / "config.yaml"
    with open(config_save_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False)

    return path


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    logger.info(
        "Loaded checkpoint from %s (phase=%s, epoch=%d)",
        checkpoint_path,
        checkpoint.get("phase", "unknown"),
        checkpoint.get("epoch", -1),
    )
    return checkpoint


def get_gpu_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0.0


def get_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> LambdaLR:
    """Linear warmup then cosine decay scheduler.

    Args:
        optimizer: The optimizer to schedule.
        warmup_steps: Number of warmup steps.
        total_steps: Total training steps.

    Returns:
        LambdaLR scheduler.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


def info_nce_loss(
    image_emb: torch.Tensor,
    text_emb: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    image_emb = F.normalize(image_emb, p=2, dim=-1)
    text_emb = F.normalize(text_emb, p=2, dim=-1)
    logits = torch.matmul(image_emb, text_emb.T) / temperature
    batch_size = logits.size(0)
    labels = torch.arange(batch_size, device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return (loss_i2t + loss_t2i) / 2.0


def modality_entropy_regulariser(gate_weights: torch.Tensor) -> torch.Tensor:
    w = gate_weights.clamp(min=1e-8)
    entropy = -(w * w.log()).sum(dim=-1).mean()
    return entropy


class FocalLoss(nn.Module):
    """Binary Focal Loss with class weighting.

    Args:
        gamma: Focusing parameter (2.0 recommended).
        pos_weight: Weight for positive (hateful) class.
        reduction: 'mean' or 'sum'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma
        focal_loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        return focal_loss.sum()


def compute_pos_weight(train_loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Compute positive class weight from training labels for Focal loss.

    Args:
        train_loader: Training DataLoader.
        device: Target device.

    Returns:
        Scalar pos_weight tensor.
    """
    import pandas as pd

    logger.info("Computing pos_weight from training labels...")

    try:
        df = train_loader.dataset.df
        counts = df["label"].value_counts()
        n_neg = int(counts.get(0, 0))
        n_pos = int(counts.get(1, 0))
    except AttributeError:
        try:
            data_dir = Path("data")
            df = pd.read_csv(data_dir / "train.csv")
            counts = df["label"].value_counts()
            n_neg = int(counts.get(0, 0))
            n_pos = int(counts.get(1, 0))
        except Exception:
            logger.warning("Could not compute pos_weight. Using 3.0.")
            return torch.tensor([3.0], device=device)

    if n_pos == 0:
        logger.warning("No positive samples found. Using pos_weight=3.0")
        return torch.tensor([3.0], device=device)

    weight = n_neg / n_pos
    logger.info(
        "Class counts -- negative: %d, positive: %d -> pos_weight: %.3f",
        n_neg, n_pos, weight,
    )
    return torch.tensor([weight], device=device)


# ---------------------------------------------------------------------------
# Training phases
# ---------------------------------------------------------------------------


def train_phase1_contrastive(
    model: HateMMModel,
    train_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    dry_run: bool = False,
    wandb_run: Optional[Any] = None,
) -> HateMMModel:
    """Phase 1: Contrastive pretraining of projection heads."""
    logger.info("=" * 60)
    logger.info("PHASE 1: Contrastive Pretraining")
    logger.info("=" * 60)

    epochs = config["training"]["phase1_epochs"]
    lr = config["training"]["learning_rate"]
    temperature = config["training"]["contrastive_temperature"]
    use_fp16 = config["training"]["fp16"]
    max_grad_norm = config["training"]["max_grad_norm"]
    grad_accum_steps = config["training"]["grad_accumulation_steps"]
    warmup_steps = config["training"]["warmup_steps"]
    log_interval = config["wandb"]["log_interval"]

    params = (
        list(model.vision_encoder.parameters())
        + list(model.text_encoder.parameters())
        + list(model.image_projection.parameters())
        + list(model.text_projection.parameters())
    )
    params = [p for p in params if p.requires_grad]

    optimizer = AdamW(params, lr=lr, weight_decay=config["training"]["weight_decay"])

    total_steps = epochs * len(train_loader) // grad_accum_steps
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Phase1 Epoch {epoch + 1}/{epochs}", leave=True)

        for batch_idx, batch in enumerate(pbar):
            if dry_run and batch_idx >= 2:
                logger.info("Dry run: stopping Phase 1 epoch early.")
                break

            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            with autocast("cuda", enabled=use_fp16):
                image_proj, text_proj = model.get_contrastive_embeddings(
                    images, input_ids, attention_mask
                )
                loss = info_nce_loss(image_proj, text_proj, temperature)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            batch_loss = loss.item() * grad_accum_steps
            epoch_loss += batch_loss
            num_batches += 1

            pbar.set_postfix(loss=f"{batch_loss:.4f}", gpu_mb=f"{get_gpu_memory_mb():.0f}")

            if wandb_run and global_step % log_interval == 0:
                wandb_run.log({
                    "phase1/loss": batch_loss,
                    "phase1/lr": optimizer.param_groups[0]["lr"],
                    "phase1/gpu_memory_mb": get_gpu_memory_mb(),
                    "global_step": global_step,
                })

        avg_loss = epoch_loss / max(num_batches, 1)
        logger.info("Phase 1 Epoch %d/%d — avg loss: %.4f", epoch + 1, epochs, avg_loss)

        if wandb_run:
            wandb_run.log({"phase1/epoch_loss": avg_loss, "epoch": epoch + 1})

    logger.info("Phase 1 complete.")
    return model


def validate(
    model: HateMMModel,
    val_loader: DataLoader,
    criterion: nn.Module,
    config: Dict[str, Any],
    device: torch.device,
    dry_run: bool = False,
) -> Tuple[float, float, float]:
    """Run validation and return loss, AUROC, F1."""
    model.eval()
    all_labels: List[int] = []
    all_probs: List[float] = []
    all_preds: List[int] = []
    total_loss = 0.0
    num_batches = 0
    use_fp16 = config["training"]["fp16"]
    num_classes = config["model"]["num_classes"]

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if dry_run and batch_idx >= 2:
                break

            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            ocr_input_ids = batch["ocr_input_ids"].to(device, non_blocking=True)
            ocr_attention_mask = batch["ocr_attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            image_mask = batch["image_mask"].to(device, non_blocking=True)
            text_mask = batch["text_mask"].to(device, non_blocking=True)
            ocr_mask = batch["ocr_mask"].to(device, non_blocking=True)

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

                if num_classes == 2:
                    loss = criterion(logits[:, 1], labels.float())
                    probs = torch.sigmoid(logits[:, 1])
                else:
                    loss = criterion(logits, labels)
                    probs = F.softmax(logits, dim=-1)[:, 1]

            total_loss += loss.item()
            num_batches += 1

            preds = (probs > 0.5).long()
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / max(num_batches, 1)

    try:
        auroc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        logger.warning("AUROC computation failed. Setting to 0.0.")
        auroc = 0.0

    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, auroc, f1


def train_phase2_finetune(
    model: HateMMModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    pos_weight: Optional[torch.Tensor] = None,
    dry_run: bool = False,
    wandb_run: Optional[Any] = None,
) -> HateMMModel:
    """Phase 2: Full fine-tuning with Focal loss + entropy regulariser."""
    logger.info("=" * 60)
    logger.info("PHASE 2: Full Fine-tuning")
    logger.info("=" * 60)

    epochs = config["training"]["phase2_epochs"]
    lr = config["training"]["learning_rate"]
    use_fp16 = config["training"]["fp16"]
    max_grad_norm = config["training"]["max_grad_norm"]
    grad_accum_steps = config["training"]["grad_accumulation_steps"]
    patience = config["training"]["early_stopping_patience"]
    entropy_weight = config["training"]["modality_entropy_weight"]
    warmup_steps = config["training"]["warmup_steps"]
    log_interval = config["wandb"]["log_interval"]
    num_classes = config["model"]["num_classes"]
    focal_gamma = config["training"].get("focal_loss_gamma", 2.0)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=config["training"]["weight_decay"])

    total_steps = epochs * len(train_loader) // grad_accum_steps
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    if num_classes == 2:
        criterion = FocalLoss(gamma=focal_gamma, pos_weight=pos_weight)
        logger.info(
            "Using FocalLoss (gamma=%.1f, pos_weight=%s)",
            focal_gamma,
            f"{pos_weight.item():.3f}" if pos_weight is not None else "None",
        )
    else:
        criterion = nn.CrossEntropyLoss()

    best_auroc = 0.0
    patience_counter = 0
    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Phase2 Epoch {epoch + 1}/{epochs}", leave=True)

        for batch_idx, batch in enumerate(pbar):
            if dry_run and batch_idx >= 2:
                logger.info("Dry run: stopping Phase 2 epoch early.")
                break

            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            ocr_input_ids = batch["ocr_input_ids"].to(device, non_blocking=True)
            ocr_attention_mask = batch["ocr_attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            image_mask = batch["image_mask"].to(device, non_blocking=True)
            text_mask = batch["text_mask"].to(device, non_blocking=True)
            ocr_mask = batch["ocr_mask"].to(device, non_blocking=True)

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
                    cls_loss = criterion(logits[:, 1], labels.float())
                else:
                    cls_loss = criterion(logits, labels)

                # Entropy regulariser — higher weight forces balanced modality use
                entropy_reg = modality_entropy_regulariser(gate_weights)
                loss = cls_loss - entropy_weight * entropy_reg
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            batch_loss = loss.item() * grad_accum_steps
            epoch_loss += batch_loss
            num_batches += 1

            avg_weights = gate_weights.mean(dim=0).detach().cpu().numpy()
            pbar.set_postfix(
                loss=f"{batch_loss:.4f}",
                img_w=f"{avg_weights[0]:.2f}",
                txt_w=f"{avg_weights[1]:.2f}",
                ocr_w=f"{avg_weights[2]:.2f}",
                gpu_mb=f"{get_gpu_memory_mb():.0f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

            if wandb_run and global_step % log_interval == 0:
                wandb_run.log({
                    "phase2/train_loss": batch_loss,
                    "phase2/cls_loss": cls_loss.item(),
                    "phase2/entropy_reg": entropy_reg.item(),
                    "phase2/gate_weight_image": float(avg_weights[0]),
                    "phase2/gate_weight_text": float(avg_weights[1]),
                    "phase2/gate_weight_ocr": float(avg_weights[2]),
                    "phase2/lr": optimizer.param_groups[0]["lr"],
                    "phase2/gpu_memory_mb": get_gpu_memory_mb(),
                    "global_step": global_step,
                })

        avg_train_loss = epoch_loss / max(num_batches, 1)

        val_loss, val_auroc, val_f1 = validate(
            model, val_loader, criterion, config, device, dry_run=dry_run
        )

        logger.info(
            "Phase 2 Epoch %d/%d — train_loss: %.4f | val_loss: %.4f | "
            "val_auroc: %.4f | val_f1: %.4f",
            epoch + 1, epochs, avg_train_loss, val_loss, val_auroc, val_f1,
        )

        if wandb_run:
            wandb_run.log({
                "phase2/epoch_train_loss": avg_train_loss,
                "phase2/val_loss": val_loss,
                "phase2/val_auroc": val_auroc,
                "phase2/val_f1": val_f1,
                "epoch": epoch + 1,
            })

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            patience_counter = 0
            save_checkpoint(
                model, optimizer, epoch + 1, "phase2", val_auroc,
                config, checkpoint_dir, "best_model.pt",
            )
        else:
            patience_counter += 1
            logger.info("No improvement. Patience: %d/%d", patience_counter, patience)
            if patience_counter >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch + 1)
                break

    best_path = checkpoint_dir / "best_model.pt"
    if best_path.exists():
        load_checkpoint(best_path, model, device=device)
        logger.info("Loaded best Phase 2 model (AUROC=%.4f)", best_auroc)

    return model


def train_phase3_hard_negatives(
    model: HateMMModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    pos_weight: Optional[torch.Tensor] = None,
    dry_run: bool = False,
    wandb_run: Optional[Any] = None,
) -> HateMMModel:
    """Phase 3: Hard negative mining and re-training."""
    logger.info("=" * 60)
    logger.info("PHASE 3: Hard Negative Mining")
    logger.info("=" * 60)

    epochs = config["training"]["phase3_epochs"]
    lr = config["training"]["learning_rate"] * 0.1
    use_fp16 = config["training"]["fp16"]
    max_grad_norm = config["training"]["max_grad_norm"]
    grad_accum_steps = config["training"]["grad_accumulation_steps"]
    focal_gamma = config["training"].get("focal_loss_gamma", 2.0)
    confidence_threshold = config["training"]["hard_negative_confidence_threshold"]
    num_classes = config["model"]["num_classes"]
    log_interval = config["wandb"]["log_interval"]

    logger.info("Identifying hard negatives (confidence < %.2f)...", confidence_threshold)
    model.eval()
    hard_indices: List[int] = []

    with torch.no_grad():
        sample_idx = 0
        for batch_idx, batch in enumerate(tqdm(train_loader, desc="Mining")):
            if dry_run and batch_idx >= 2:
                break

            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            ocr_input_ids = batch["ocr_input_ids"].to(device, non_blocking=True)
            ocr_attention_mask = batch["ocr_attention_mask"].to(device, non_blocking=True)
            image_mask = batch["image_mask"].to(device, non_blocking=True)
            text_mask = batch["text_mask"].to(device, non_blocking=True)
            ocr_mask = batch["ocr_mask"].to(device, non_blocking=True)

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
            if num_classes == 2:
                probs = torch.sigmoid(logits[:, 1])
            else:
                probs = F.softmax(logits, dim=-1).max(dim=-1).values

            for i in range(probs.size(0)):
                confidence = probs[i].item()
                if abs(confidence - 0.5) < (confidence_threshold - 0.5):
                    hard_indices.append(sample_idx + i)

            sample_idx += probs.size(0)

    logger.info(
        "Found %d hard negatives out of %d training samples (%.1f%%)",
        len(hard_indices),
        len(train_loader.dataset),
        100.0 * len(hard_indices) / max(len(train_loader.dataset), 1),
    )

    if len(hard_indices) == 0:
        logger.info("No hard negatives found. Skipping Phase 3.")
        return model

    hard_dataset = Subset(train_loader.dataset, hard_indices)
    hard_loader = DataLoader(
        hard_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        collate_fn=hatemm_collate_fn,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=config["training"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    total_steps = epochs * len(hard_loader) // grad_accum_steps
    scheduler = get_warmup_cosine_scheduler(optimizer, min(200, total_steps // 10), total_steps)

    if num_classes == 2:
        criterion = FocalLoss(gamma=focal_gamma, pos_weight=pos_weight)
        logger.info(
            "Phase 3 using FocalLoss (gamma=%.1f, pos_weight=%s)",
            focal_gamma,
            f"{pos_weight.item():.3f}" if pos_weight is not None else "None",
        )
    else:
        criterion = nn.CrossEntropyLoss()

    best_auroc = 0.0
    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(hard_loader, desc=f"Phase3 Epoch {epoch + 1}/{epochs}", leave=True)

        for batch_idx, batch in enumerate(pbar):
            if dry_run and batch_idx >= 2:
                logger.info("Dry run: stopping Phase 3 epoch early.")
                break

            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            ocr_input_ids = batch["ocr_input_ids"].to(device, non_blocking=True)
            ocr_attention_mask = batch["ocr_attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            image_mask = batch["image_mask"].to(device, non_blocking=True)
            text_mask = batch["text_mask"].to(device, non_blocking=True)
            ocr_mask = batch["ocr_mask"].to(device, non_blocking=True)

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
                if num_classes == 2:
                    loss = criterion(logits[:, 1], labels.float())
                else:
                    loss = criterion(logits, labels)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            batch_loss = loss.item() * grad_accum_steps
            epoch_loss += batch_loss
            num_batches += 1
            pbar.set_postfix(loss=f"{batch_loss:.4f}")

            if wandb_run and global_step % log_interval == 0:
                wandb_run.log({
                    "phase3/train_loss": batch_loss,
                    "phase3/gpu_memory_mb": get_gpu_memory_mb(),
                    "global_step": global_step,
                })

        avg_loss = epoch_loss / max(num_batches, 1)

        val_loss, val_auroc, val_f1 = validate(
            model, val_loader, criterion, config, device, dry_run=dry_run
        )

        logger.info(
            "Phase 3 Epoch %d/%d — train_loss: %.4f | val_loss: %.4f | "
            "val_auroc: %.4f | val_f1: %.4f",
            epoch + 1, epochs, avg_loss, val_loss, val_auroc, val_f1,
        )

        if wandb_run:
            wandb_run.log({
                "phase3/epoch_train_loss": avg_loss,
                "phase3/val_loss": val_loss,
                "phase3/val_auroc": val_auroc,
                "phase3/val_f1": val_f1,
                "epoch": epoch + 1,
            })

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            save_checkpoint(
                model, optimizer, epoch + 1, "phase3", val_auroc,
                config, checkpoint_dir, "best_model.pt",
            )

    logger.info("Phase 3 complete.")
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="HateMM Training Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase3-only", action="store_true")
    args = parser.parse_args()

    setup_logging()
    config = load_config(Path(args.config))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        logger.info(
            "GPU Memory: %.0f MB total",
            torch.cuda.get_device_properties(0).total_memory / 1024 / 1024,
        )

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(config)
    logger.info(
        "Dataloaders ready — train: %d batches, val: %d batches, test: %d batches",
        len(train_loader), len(val_loader), len(test_loader),
    )

    logger.info("Building HateMMModel...")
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
        use_gradient_checkpointing=config["model"]["use_gradient_checkpointing"],
        freeze_text_encoder_completely=config["model"].get("freeze_text_encoder_completely", False),
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model params — total: %s, trainable: %s (%.1f%%)",
        f"{total_params:,}", f"{trainable_params:,}",
        100.0 * trainable_params / total_params,
    )

    if config["model"].get("use_torch_compile", False):
        try:
            logger.info("Compiling model with torch.compile()...")
            model = torch.compile(model)
            logger.info("torch.compile() applied successfully.")
        except Exception:
            logger.warning("torch.compile() failed, continuing without.")

    wandb_run = None
    if not args.dry_run:
        try:
            import wandb
            wandb_run = wandb.init(
                project=config["wandb"]["project"],
                entity=config["wandb"]["entity"],
                config=config,
                resume="allow",
            )
            logger.info("Wandb initialised — project: %s", config["wandb"]["project"])
        except Exception:
            logger.warning("Wandb initialisation failed, continuing without.")

    # Compute class weights
    pos_weight: Optional[torch.Tensor] = None
    if config["training"].get("class_weight_auto", False):
        pos_weight = compute_pos_weight(train_loader, device)

    # Resume from checkpoint
    best_ckpt_path = checkpoint_dir / "best_model.pt"
    if (args.resume or args.phase3_only) and best_ckpt_path.exists():
        backup_path = checkpoint_dir / "best_model_backup.pt"
        shutil.copy2(best_ckpt_path, backup_path)
        logger.info("Backed up existing checkpoint to %s", backup_path)
        load_checkpoint(best_ckpt_path, model, device=device)
        logger.info("Loaded checkpoint from %s for resume.", best_ckpt_path)
    elif args.resume or args.phase3_only:
        logger.warning("No checkpoint found. Running full pipeline.")
        args.resume = False
        args.phase3_only = False

    # Phase 1
    if not args.resume and not args.phase3_only:
        model = train_phase1_contrastive(
            model, train_loader, config, device,
            dry_run=args.dry_run, wandb_run=wandb_run,
        )
    else:
        logger.info("Skipping Phase 1 (--resume or --phase3-only).")

    # Phase 2
    if not args.phase3_only:
        model = train_phase2_finetune(
            model, train_loader, val_loader, config, device,
            checkpoint_dir=checkpoint_dir,
            pos_weight=pos_weight,
            dry_run=args.dry_run, wandb_run=wandb_run,
        )
    else:
        logger.info("Skipping Phase 2 (--phase3-only).")

    # Phase 3
    model = train_phase3_hard_negatives(
        model, train_loader, val_loader, config, device,
        checkpoint_dir=checkpoint_dir,
        pos_weight=pos_weight,
        dry_run=args.dry_run, wandb_run=wandb_run,
    )

    # Final validation
    focal_gamma = config["training"].get("focal_loss_gamma", 2.0)
    if config["model"]["num_classes"] == 2:
        criterion = FocalLoss(gamma=focal_gamma, pos_weight=pos_weight)
    else:
        criterion = nn.CrossEntropyLoss()

    val_loss, val_auroc, val_f1 = validate(
        model, val_loader, criterion, config, device, dry_run=args.dry_run,
    )
    logger.info(
        "FINAL — val_loss: %.4f | val_auroc: %.4f | val_f1: %.4f",
        val_loss, val_auroc, val_f1,
    )

    if wandb_run:
        wandb_run.finish()

    logger.info("Training complete. Best model saved to %s", checkpoint_dir)


if __name__ == "__main__":
    main()
