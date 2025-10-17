import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
import gradio as gr
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def build_tf(img_size=224):
    return transforms.Compose([
        transforms.Resize(int(img_size*1.15), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def load_model(model_path: Path | None, class_map_path: Path | None):
    if model_path is None or not model_path.exists():
        class_names = ["recyclable","organic","general"]
        def mock_predict(x):
            b = x.shape[0]
            return torch.tensor([[0.60,0.25,0.15]]).repeat(b,1)
        return None, class_names, mock_predict

    ckpt = torch.load(model_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    class_to_idx = ckpt.get("class_to_idx") if isinstance(ckpt, dict) else None

    if class_map_path and class_map_path.exists():
        with open(class_map_path, "r", encoding="utf-8") as f:
            class_to_idx = json.load(f)

    if class_to_idx is None:
        class_names = ["recyclable","organic","general"]
    else:
        idx_to_class = {int(v):k for k,v in class_to_idx.items()}
        class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    model = mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(class_names))
    model.load_state_dict(state, strict=False)
    model.eval()

    @torch.no_grad()
    def predict(x):  # x: [B,C,H,W]
        return torch.softmax(model(x), dim=1)

    return model, class_names, predict

def build_app(model_path: str | None, class_map: str | None, img_size=224, tau: float | None=None):
    tf = build_tf(img_size)
    _, class_names, predict = load_model(Path(model_path) if model_path else None,
                                         Path(class_map) if class_map else None)

    def infer(img: Image.Image):
        x = tf(img.convert("RGB")).unsqueeze(0)
        probs = predict(x).numpy()[0].tolist()
        top_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        top_p = float(probs[top_idx])
        label = class_names[top_idx]
        if tau is not None and top_p < float(tau):
            label = "unsure"
        return {class_names[i]: float(p) for i,p in enumerate(probs)}, label, top_p
     

    with gr.Blocks(title="Waste Classifier (Minimal)") as demo:
        gr.Markdown("## Waste Classifier Minimal Demo  \nUpload an image or use the camera.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Input", sources=["upload","webcam"], streaming=False)
                btn = gr.Button("Predict")            
                
            with gr.Column():
                out_probs = gr.Label(num_top_classes=3, label="Probabilities")
                out_label = gr.Textbox(label="Prediction / Unsure")
                out_conf  = gr.Number(label="Confidence (max prob)")
        btn.click(fn=infer, inputs=[inp], outputs=[out_probs, out_label, out_conf])
    return demo



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--class_map", type=str, default=None)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--tau", type=float, default=None)
    args = ap.parse_args()

    demo = build_app(args.model, args.class_map, args.img_size, args.tau)
    demo.launch()
