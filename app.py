from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms, models
import gradio as gr

# 1. Setup Device, Paths & Classes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
CLASSES = sorted(p.name for p in (BASE_DIR / "data" / "train").iterdir() if p.is_dir())

# 2. Load Trained ResNet18 Model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(BASE_DIR / "best_defect_resnet18.pth", weights_only=True))
model = model.to(device)
model.eval()

# 3. Same Preprocessing Used in Validation/Test
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_defect(image):
    if image is None:
        return {}
    img_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

# 4. Build Gradio Interface
demo = gr.Interface(
    fn=predict_defect,
    inputs=gr.Image(type="pil", label="Upload Metal Surface Image"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Defect"),
    title="Industrial Metal Surface Defect Detector",
    description="Upload a metal surface image to classify the defect using your locally trained ResNet18 model."
)

if __name__ == "__main__":
    demo.launch()
