"""
HateMM Dataset
===============

Dataset class for the HateMM multimodal harmful content classifier.

Handles:
    - Loading image + text + label from a CSV file
    - Reading pre-extracted OCR text from the CSV (no live EasyOCR)
    - Image transforms (resize, crop, normalize for ViT)
    - RoBERTa tokenization for text and OCR
    - Missing-modality augmentation during training
    - Custom collate function for DataLoader
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import RobertaTokenizer

logger = logging.getLogger(__name__)


def get_image_transforms(image_size: int = 224) -> transforms.Compose:
    """Build the image transform pipeline for ViT input.

    Args:
        image_size: Target spatial size (pixels).

    Returns:
        A torchvision Compose transform.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class HateMMDataset(Dataset):
    """PyTorch Dataset for the HateMM multimodal classifier.

    Loads images, text captions, and pre-extracted OCR text from a CSV.
    Applies modality-specific transforms, tokenization, and missing-modality
    augmentation during training.

    Key behaviour:
        - missing_text_prob should be HIGH (0.40) to force the ViT to learn
          visual features instead of relying on RoBERTa as a shortcut.
        - OCR text is read directly from the CSV (no live EasyOCR calls).
        - If image fails to load, returns a black tensor as fallback.

    Args:
        csv_path: Path to CSV with columns image_path, text, label, ocr_text.
        tokenizer: A RobertaTokenizer instance.
        image_size: Target image size for transforms.
        max_text_length: Maximum token sequence length.
        is_training: Whether to apply missing-modality augmentation.
        missing_image_prob: Probability of zeroing the image modality.
        missing_text_prob: Probability of zeroing the text modality.
            Set to 0.40 to cure multimodal collapse.
        missing_ocr_prob: Probability of zeroing the OCR modality.
        data_root: Optional root directory prepended to image paths.
    """

    def __init__(
        self,
        csv_path: Path,
        tokenizer: RobertaTokenizer,
        image_size: int = 224,
        max_text_length: int = 128,
        is_training: bool = True,
        missing_image_prob: float = 0.05,
        missing_text_prob: float = 0.40,
        missing_ocr_prob: float = 0.10,
        data_root: Optional[Path] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length
        self.is_training = is_training
        self.missing_image_prob = missing_image_prob
        self.missing_text_prob = missing_text_prob
        self.missing_ocr_prob = missing_ocr_prob
        self.data_root = Path(data_root) if data_root else self.csv_path.parent

        logger.info("Loading dataset from %s", self.csv_path)
        self.df = pd.read_csv(self.csv_path)

        required_cols = ["image_path", "text", "label"]
        missing = [c for c in required_cols if c not in self.df.columns]
        assert not missing, f"CSV missing columns: {missing}"

        logger.info("Dataset loaded: %d samples", len(self.df))

        self.transform = get_image_transforms(image_size)

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and transform an image, returning black tensor on failure."""
        # image_path in CSV is an absolute path already
        path = Path(image_path)
        if not path.is_absolute():
            path = self.data_root / image_path

        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img)
        except Exception:
            logger.debug(
                "Failed to load image %s:\n%s",
                path,
                traceback.format_exc(),
            )
            return torch.zeros(3, 224, 224)

    def _tokenize(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenize text with RoBERTa tokenizer.

        Args:
            text: Input text. Empty or non-string gets [NO_TEXT] placeholder.

        Returns:
            Dict with input_ids and attention_mask tensors.
        """
        if not isinstance(text, str) or not text.strip():
            text = "[NO_TEXT]"

        encoding = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

    def _zero_text(self, tokens: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Zero out token tensors to simulate missing text modality."""
        return {
            "input_ids": torch.zeros_like(tokens["input_ids"]),
            "attention_mask": torch.zeros_like(tokens["attention_mask"]),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample.

        Returns:
            Dict with image, input_ids, attention_mask, ocr_input_ids,
            ocr_attention_mask, label, image_mask, text_mask, ocr_mask.
        """
        row = self.df.iloc[idx]

        # Load image
        image = self._load_image(str(row["image_path"]))

        # Tokenize caption text
        raw_text = str(row["text"]) if pd.notna(row["text"]) else ""
        text_tokens = self._tokenize(raw_text)

        # Read pre-extracted OCR from CSV — no live EasyOCR
        raw_ocr = row.get("ocr_text", "[NO_OCR]")
        if not isinstance(raw_ocr, str) or pd.isna(raw_ocr) or not str(raw_ocr).strip():
            raw_ocr = "[NO_OCR]"
        ocr_tokens = self._tokenize(str(raw_ocr))

        label = torch.tensor(int(row["label"]), dtype=torch.long)

        # Missing modality flags
        image_mask = torch.tensor(False, dtype=torch.bool)
        text_mask = torch.tensor(False, dtype=torch.bool)
        ocr_mask = torch.tensor(False, dtype=torch.bool)

        if self.is_training:
            # Image dropout
            if np.random.random() < self.missing_image_prob:
                image = torch.zeros_like(image)
                image_mask = torch.tensor(True, dtype=torch.bool)

            # Text dropout — HIGH probability (0.40) to cure multimodal collapse.
            # Forces the ViT to learn visual features instead of relying on RoBERTa.
            if np.random.random() < self.missing_text_prob:
                text_tokens = self._zero_text(text_tokens)
                text_mask = torch.tensor(True, dtype=torch.bool)

            # OCR dropout
            if np.random.random() < self.missing_ocr_prob:
                ocr_tokens = self._zero_text(ocr_tokens)
                ocr_mask = torch.tensor(True, dtype=torch.bool)

        return {
            "image": image,
            "input_ids": text_tokens["input_ids"],
            "attention_mask": text_tokens["attention_mask"],
            "ocr_input_ids": ocr_tokens["input_ids"],
            "ocr_attention_mask": ocr_tokens["attention_mask"],
            "label": label,
            "image_mask": image_mask,
            "text_mask": text_mask,
            "ocr_mask": ocr_mask,
        }


def hatemm_collate_fn(
    batch: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Collate a list of samples into a batched dict.

    Args:
        batch: List of sample dicts from HateMMDataset.__getitem__.

    Returns:
        Collated dict with batched tensors.
    """
    collated: Dict[str, torch.Tensor] = {}
    keys = batch[0].keys()
    for key in keys:
        collated[key] = torch.stack([sample[key] for sample in batch], dim=0)
    return collated


def create_dataloaders(
    config: Dict[str, Any],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, test DataLoaders from config.

    Uses stratified splitting to maintain class balance.
    Reuses existing split CSVs if already present to ensure consistency.

    Args:
        config: Full configuration dict loaded from config.yaml.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    from sklearn.model_selection import train_test_split

    csv_path = Path(config["paths"]["data_csv"])
    data_dir = csv_path.parent

    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "val.csv"
    test_csv = data_dir / "test.csv"

    logger.info("Loading RoBERTa tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

    # Only re-split if split CSVs don't exist yet
    if not (train_csv.exists() and val_csv.exists() and test_csv.exists()):
        df = pd.read_csv(csv_path)
        train_ratio = config["data"]["train_split"]
        val_ratio = config["data"]["val_split"]
        test_ratio = config["data"]["test_split"]

        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
            f"Splits must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        )

        train_df, temp_df = train_test_split(
            df, test_size=(val_ratio + test_ratio),
            stratify=df["label"], random_state=42,
        )
        relative_test_ratio = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df, test_size=relative_test_ratio,
            stratify=temp_df["label"], random_state=42,
        )

        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        test_df.to_csv(test_csv, index=False)

        logger.info(
            "Dataset split — train: %d, val: %d, test: %d",
            len(train_df), len(val_df), len(test_df),
        )
    else:
        train_size = len(pd.read_csv(train_csv))
        val_size = len(pd.read_csv(val_csv))
        test_size = len(pd.read_csv(test_csv))
        logger.info(
            "Dataset split — train: %d, val: %d, test: %d",
            train_size, val_size, test_size,
        )

    dataset_kwargs = {
        "tokenizer": tokenizer,
        "image_size": config["data"]["image_size"],
        "max_text_length": config["data"]["max_text_length"],
    }

    train_dataset = HateMMDataset(
        csv_path=train_csv,
        is_training=True,
        missing_image_prob=config["data"]["missing_image_prob"],
        missing_text_prob=config["data"]["missing_text_prob"],
        missing_ocr_prob=config["data"]["missing_ocr_prob"],
        **dataset_kwargs,
    )

    val_dataset = HateMMDataset(
        csv_path=val_csv,
        is_training=False,
        **dataset_kwargs,
    )

    test_dataset = HateMMDataset(
        csv_path=test_csv,
        is_training=False,
        **dataset_kwargs,
    )

    loader_kwargs = {
        "collate_fn": hatemm_collate_fn,
        "num_workers": config["training"]["num_workers"],
        "pin_memory": True,
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        **loader_kwargs,
    )

    return train_loader, val_loader, test_loader
