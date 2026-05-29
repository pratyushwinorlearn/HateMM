"""
HateMM Inference Script
=========================

Run inference on a single image and text using the trained HateMM model.

Usage:
    python predict.py --image path/to/image.jpg --text "some text caption" --ocr "optional ocr text"
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import RobertaTokenizer
from torch.amp import autocast

from evaluate import load_config, load_model
from dataset import get_image_transforms

def predict(
    model,
    config,
    tokenizer,
    image_path,
    text,
    ocr_text,
    device
):
    # 1. Transform Image
    transform = get_image_transforms(config["data"]["image_size"])
    if image_path and Path(image_path).exists():
        img = Image.open(image_path).convert("RGB")
        image_tensor = transform(img).unsqueeze(0).to(device)
        image_mask = torch.tensor([False], dtype=torch.bool, device=device)
    else:
        print(f"Warning: Image not found at {image_path}, missing image modality will be used.")
        image_tensor = torch.zeros(1, 3, config["data"]["image_size"], config["data"]["image_size"], device=device)
        image_mask = torch.tensor([True], dtype=torch.bool, device=device)

    # 2. Tokenize Text
    if not text or not text.strip():
        text = "[NO_TEXT]"
    text_encoding = tokenizer(
        text,
        max_length=config["data"]["max_text_length"],
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids = text_encoding["input_ids"].to(device)
    attention_mask = text_encoding["attention_mask"].to(device)
    text_mask = torch.tensor([text == "[NO_TEXT]"], dtype=torch.bool, device=device)

    # 3. Tokenize OCR
    if not ocr_text or not ocr_text.strip():
        ocr_text = "[NO_OCR]"
    ocr_encoding = tokenizer(
        ocr_text,
        max_length=config["data"]["max_text_length"],
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    ocr_input_ids = ocr_encoding["input_ids"].to(device)
    ocr_attention_mask = ocr_encoding["attention_mask"].to(device)
    ocr_mask = torch.tensor([ocr_text == "[NO_OCR]"], dtype=torch.bool, device=device)

    # 4. Inference
    use_fp16 = config["training"]["fp16"]
    num_classes = config["model"]["num_classes"]

    with torch.no_grad():
        with autocast("cuda", enabled=use_fp16):
            outputs = model(
                image=image_tensor,
                input_ids=input_ids,
                attention_mask=attention_mask,
                ocr_input_ids=ocr_input_ids,
                ocr_attention_mask=ocr_attention_mask,
                image_mask=image_mask,
                text_mask=text_mask,
                ocr_mask=ocr_mask,
            )

        logits = outputs["logits"]
        gate_weights = outputs.get("gate_weights", None)

        if num_classes == 2:
            probs = torch.sigmoid(logits[:, 1])
        else:
            probs = F.softmax(logits, dim=-1)[:, 1]

        pred = (probs > 0.5).long().item()
        prob = probs.item()

    return pred, prob, gate_weights

def main():
    parser = argparse.ArgumentParser(description="Test HateMM on a single sample.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt", help="Path to model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to the image file")
    parser.add_argument("--text", type=str, default="", help="Caption or text associated with the post")
    parser.add_argument("--ocr", type=str, default="", help="Pre-extracted OCR text")
    
    args = parser.parse_args()

    # Load config and model
    config = load_config(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")
    model = load_model(config, Path(args.checkpoint), device)

    # Load Tokenizer
    print("Loading RoBERTa tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

    print("\nRunning inference...")
    pred, prob, gate_weights = predict(
        model=model,
        config=config,
        tokenizer=tokenizer,
        image_path=args.image,
        text=args.text,
        ocr_text=args.ocr,
        device=device
    )

    print("=" * 40)
    print("PREDICTION RESULTS")
    print("=" * 40)
    print(f"Label:       {'Hateful' if pred == 1 else 'Not Hateful'}")
    print(f"Confidence:  {prob:.4f}")
    print("=" * 40)
    
    if gate_weights is not None:
        gw = gate_weights.cpu().numpy()[0]
        print("Modality Gate Weights:")
        print(f"  Image: {gw[0]:.4f}")
        print(f"  Text:  {gw[1]:.4f}")
        print(f"  OCR:   {gw[2]:.4f}")
        print("=" * 40)

if __name__ == "__main__":
    main()
