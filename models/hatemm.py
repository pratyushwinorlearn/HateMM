"""
HateMM Model Architecture
==========================

Multimodal harmful content classifier using three modalities:
- Vision (ViT-B/16 via timm)
- Text caption (RoBERTa-base via HuggingFace)
- OCR text extracted from images (shared RoBERTa-base)

Components:
    1. Three encoders (vision, text, OCR)
    2. Projection heads mapping each to a shared 768-dim space
    3. Modality-Gated Attention (MGA) for adaptive fusion
    4. Cross-Modal Transformer for inter-modality reasoning
    5. Classifier head for final prediction
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel

logger = logging.getLogger(__name__)


class ProjectionHead(nn.Module):
    """Projects encoder output into a shared embedding space.

    Architecture: Linear(in_dim, out_dim) -> LayerNorm -> GELU
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layer_norm(self.linear(x)))


class ModalityGatedAttention(nn.Module):
    """Modality-Gated Attention (MGA) module.

    Computes adaptive scalar weights per modality via a softmax gate.
    Handles missing modalities by substituting a learned mask token.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate = nn.Linear(3 * hidden_dim, 3)

        self.mask_token_image = nn.Parameter(torch.randn(hidden_dim))
        self.mask_token_text = nn.Parameter(torch.randn(hidden_dim))
        self.mask_token_ocr = nn.Parameter(torch.randn(hidden_dim))

    def forward(
        self,
        image_emb: torch.Tensor,
        text_emb: torch.Tensor,
        ocr_emb: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply modality gating with missing-modality handling."""
        # Replace missing modalities with learned mask tokens
        if image_mask is not None:
            mask_idx = image_mask.bool()
            if mask_idx.any():
                image_emb = image_emb.clone()
                image_emb[mask_idx] = self.mask_token_image.unsqueeze(0).expand(
                    mask_idx.sum(), -1
                )

        if text_mask is not None:
            mask_idx = text_mask.bool()
            if mask_idx.any():
                text_emb = text_emb.clone()
                text_emb[mask_idx] = self.mask_token_text.unsqueeze(0).expand(
                    mask_idx.sum(), -1
                )

        if ocr_mask is not None:
            mask_idx = ocr_mask.bool()
            if mask_idx.any():
                ocr_emb = ocr_emb.clone()
                ocr_emb[mask_idx] = self.mask_token_ocr.unsqueeze(0).expand(
                    mask_idx.sum(), -1
                )

        concat = torch.cat([image_emb, text_emb, ocr_emb], dim=-1)
        gate_weights = F.softmax(self.gate(concat), dim=-1)

        w_image = gate_weights[:, 0].unsqueeze(-1)
        w_text = gate_weights[:, 1].unsqueeze(-1)
        w_ocr = gate_weights[:, 2].unsqueeze(-1)

        weighted_image = image_emb * w_image
        weighted_text = text_emb * w_text
        weighted_ocr = ocr_emb * w_ocr

        return weighted_image, weighted_text, weighted_ocr, gate_weights


class HateMMModel(nn.Module):
    """HateMM: Multimodal Harmful Content Classifier.

    Args:
        num_classes: Number of output classes (default 2).
        hidden_dim: Shared embedding dimension (default 768).
        transformer_layers: Number of cross-modal transformer layers.
        transformer_heads: Number of attention heads.
        feedforward_dim: Feedforward dimension in transformer.
        dropout: Dropout rate for transformer and classifier.
        classifier_dropout_1: Dropout after first classifier layer.
        classifier_dropout_2: Dropout after second classifier layer.
        freeze_encoder_layers: Number of ViT layers to freeze from bottom.
            Ignored if freeze_text_encoder_completely=True (RoBERTa fully frozen).
        use_gradient_checkpointing: Enable gradient checkpointing.
        freeze_text_encoder_completely: If True, freeze ALL RoBERTa params
            and unfreeze ALL ViT params. Forces the vision encoder to learn.
    """

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 768,
        transformer_layers: int = 6,
        transformer_heads: int = 8,
        feedforward_dim: int = 2048,
        dropout: float = 0.1,
        classifier_dropout_1: float = 0.3,
        classifier_dropout_2: float = 0.2,
        freeze_encoder_layers: int = 4,
        use_gradient_checkpointing: bool = False,
        freeze_text_encoder_completely: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.freeze_text_encoder_completely = freeze_text_encoder_completely

        # ---- Vision Encoder: ViT-B/16 via timm ----
        logger.info("Loading ViT-B/16 vision encoder from timm...")
        self.vision_encoder = timm.create_model(
            "vit_base_patch16_224", pretrained=True, num_classes=0
        )

        if freeze_text_encoder_completely:
            # Asymmetric mode: unfreeze ALL ViT layers
            for param in self.vision_encoder.parameters():
                param.requires_grad = True
            total_vit = sum(1 for _ in self.vision_encoder.parameters())
            logger.info(
                "Froze 0/%d params in vit (FULLY UNFROZEN — forcing ViT to learn)",
                total_vit,
            )
        else:
            # Normal mode: freeze first N layers
            self._freeze_vit_layers(self.vision_encoder, freeze_encoder_layers)

        if use_gradient_checkpointing:
            self.vision_encoder.set_grad_checkpointing(enable=True)

        # ---- Text Encoder: RoBERTa-base ----
        logger.info("Loading RoBERTa-base text encoder...")
        self.text_encoder = RobertaModel.from_pretrained("roberta-base")

        if freeze_text_encoder_completely:
            # Asymmetric mode: freeze ALL RoBERTa params
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            total_roberta = sum(1 for _ in self.text_encoder.parameters())
            logger.info(
                "Froze %d/%d params in RoBERTa (FULLY FROZEN — forcing ViT to carry the load)",
                total_roberta, total_roberta,
            )
        else:
            # Normal mode: freeze first N layers
            self._freeze_roberta_layers(self.text_encoder, freeze_encoder_layers)

        if use_gradient_checkpointing and not freeze_text_encoder_completely:
            self.text_encoder.gradient_checkpointing_enable()

        # OCR encoder shares weights with text encoder
        self.ocr_encoder = self.text_encoder

        # ---- Projection Heads ----
        self.image_projection = ProjectionHead(hidden_dim, hidden_dim)
        self.text_projection = ProjectionHead(hidden_dim, hidden_dim)
        self.ocr_projection = ProjectionHead(hidden_dim, hidden_dim)

        # ---- Modality-Gated Attention ----
        self.mga = ModalityGatedAttention(hidden_dim)

        # ---- Cross-Modal Transformer ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=transformer_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.cross_modal_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_layers
        )

        # ---- Classifier Head ----
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(classifier_dropout_1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(classifier_dropout_2),
            nn.Linear(64, num_classes),
        )

        mode = "ASYMMETRIC (ViT free, RoBERTa frozen)" if freeze_text_encoder_completely else "NORMAL"
        logger.info(
            "HateMMModel initialised — classes=%d, hidden=%d, "
            "transformer_layers=%d, heads=%d, frozen_layers=%d, mode=%s",
            num_classes, hidden_dim, transformer_layers,
            transformer_heads, freeze_encoder_layers, mode,
        )

    # ------------------------------------------------------------------
    # Encoder freezing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _freeze_vit_layers(model: nn.Module, num_layers: int) -> None:
        """Freeze the first num_layers blocks of a ViT encoder."""
        if num_layers <= 0:
            return

        for param in model.patch_embed.parameters():
            param.requires_grad = False

        if hasattr(model, "cls_token") and model.cls_token is not None:
            model.cls_token.requires_grad = False
        if hasattr(model, "pos_embed") and model.pos_embed is not None:
            model.pos_embed.requires_grad = False

        for i, block in enumerate(model.blocks):
            if i < num_layers:
                for param in block.parameters():
                    param.requires_grad = False

        frozen = sum(1 for p in model.parameters() if not p.requires_grad)
        total = sum(1 for _ in model.parameters())
        logger.info("Froze %d/%d params in vit (first %d layers)", frozen, total, num_layers)

    @staticmethod
    def _freeze_roberta_layers(model: RobertaModel, num_layers: int) -> None:
        """Freeze the first num_layers layers of a RoBERTa encoder."""
        if num_layers <= 0:
            return

        for param in model.embeddings.parameters():
            param.requires_grad = False

        for i, layer in enumerate(model.encoder.layer):
            if i < num_layers:
                for param in layer.parameters():
                    param.requires_grad = False

        frozen = sum(1 for p in model.parameters() if not p.requires_grad)
        total = sum(1 for _ in model.parameters())
        logger.info(
            "Froze %d/%d params in RoBERTa (first %d layers)",
            frozen, total, num_layers,
        )

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Extract CLS token from ViT."""
        return self.vision_encoder(image)

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Extract CLS token from RoBERTa text encoder."""
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]

    def encode_ocr(
        self, ocr_input_ids: torch.Tensor, ocr_attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Extract CLS token from OCR encoder (shared RoBERTa weights)."""
        outputs = self.ocr_encoder(
            input_ids=ocr_input_ids, attention_mask=ocr_attention_mask
        )
        return outputs.last_hidden_state[:, 0, :]

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ocr_input_ids: torch.Tensor,
        ocr_attention_mask: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Full forward pass through all HateMM components."""
        image_emb = self.encode_image(image)
        text_emb = self.encode_text(input_ids, attention_mask)
        ocr_emb = self.encode_ocr(ocr_input_ids, ocr_attention_mask)

        image_proj = self.image_projection(image_emb)
        text_proj = self.text_projection(text_emb)
        ocr_proj = self.ocr_projection(ocr_emb)

        w_image, w_text, w_ocr, gate_weights = self.mga(
            image_proj, text_proj, ocr_proj,
            image_mask=image_mask,
            text_mask=text_mask,
            ocr_mask=ocr_mask,
        )

        fused = torch.stack([w_image, w_text, w_ocr], dim=1)
        transformer_out = self.cross_modal_transformer(fused)
        pooled = transformer_out.mean(dim=1)

        logits = self.classifier(pooled)

        return {
            "logits": logits,
            "gate_weights": gate_weights,
            "image_proj": image_proj,
            "text_proj": text_proj,
        }

    def get_contrastive_embeddings(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get projected image and text embeddings for contrastive pretraining."""
        image_emb = self.encode_image(image)
        text_emb = self.encode_text(input_ids, attention_mask)
        image_proj = self.image_projection(image_emb)
        text_proj = self.text_projection(text_emb)
        return image_proj, text_proj
