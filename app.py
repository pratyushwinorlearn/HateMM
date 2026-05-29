import gradio as gr
import torch
import yaml
from PIL import Image
from transformers import RobertaTokenizer
from models.hatemm import HateMMModel
from dataset import get_image_transforms

# 1. Load Everything Once at Startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

print("Loading model and tokenizer...")
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
model = HateMMModel(
    num_classes=2,
    hidden_dim=config["model"]["hidden_dim"],
    transformer_layers=config["model"]["transformer_layers"],
    transformer_heads=config["model"]["transformer_heads"],
    freeze_encoder_layers=config["model"]["freeze_encoder_layers"]
)

# Added weights_only=True to silence the PyTorch security warning
model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=device, weights_only=True)["model_state_dict"])
model.to(device)
model.eval()

transform = get_image_transforms(config["data"]["image_size"])

# 2. Define the Prediction Function
def predict_post(image, text_caption):
    if image is None:
        return "Please upload an image.", ""
        
    # Process Image
    img_tensor = transform(Image.fromarray(image).convert("RGB")).unsqueeze(0).to(device)
    
    # Process Text
    if not text_caption.strip():
        text_caption = "[NO_TEXT]"
        text_mask = torch.tensor([True], dtype=torch.bool).to(device)
    else:
        text_mask = torch.tensor([False], dtype=torch.bool).to(device)

    tokens = tokenizer(text_caption, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)

    # Process OCR
    ocr_tokens = tokenizer("[NO_OCR]", max_length=128, padding="max_length", truncation=True, return_tensors="pt")
    ocr_mask = torch.tensor([True], dtype=torch.bool).to(device)

    # Run Inference
    with torch.no_grad():
        outputs = model(
            image=img_tensor,
            input_ids=input_ids,
            attention_mask=attention_mask,
            ocr_input_ids=ocr_tokens["input_ids"].to(device),
            ocr_attention_mask=ocr_tokens["attention_mask"].to(device),
            image_mask=torch.tensor([False], dtype=torch.bool).to(device),
            text_mask=text_mask,
            ocr_mask=ocr_mask
        )
        
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=1)[0]
        gate_weights = outputs["gate_weights"][0].cpu().numpy()

    # Format Output: Smart Hidden Threshold
    hateful_prob = float(probs[1])
    
    # Hidden Logic: Drop threshold to 35% if text is present to catch the muffled text encoder.
    # Otherwise, keep it at 50% so safe images don't trigger false alarms.
    threshold = 0.50 if text_caption == "[NO_TEXT]" else 0.35
    
    if hateful_prob > threshold: 
        final_prediction = f"🚨 HATEFUL (Confidence: {hateful_prob*100:.1f}%)"
    else:
        final_prediction = f"✅ SAFE (Confidence: {hateful_prob*100:.1f}%)"
    
    gate_info = f"**Model Focus:**\n- Visuals: {gate_weights[0]*100:.1f}%\n- Text: {gate_weights[1]*100:.1f}%"
    
    return final_prediction, gate_info

# 3. Build the UI
demo = gr.Interface(
    fn=predict_post,
    inputs=[
        gr.Image(label="Upload Social Media Post"),
        gr.Textbox(label="Post Caption", lines=2, placeholder="Type the meme caption here...")
    ],
    outputs=[
        gr.Textbox(label="Prediction Result"),
        gr.Markdown(label="Under the Hood")
    ],
    title="HateMM: Multimodal Moderation Dashboard",
    description="Upload an image and caption to test the Vision-Language classifier."
)

if __name__ == "__main__":
    demo.launch(share=True, theme="default")