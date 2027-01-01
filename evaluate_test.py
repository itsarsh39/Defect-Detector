from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "data" / "test"

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_data = datasets.ImageFolder(TEST_DIR, transform=test_transform)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
classes = test_data.classes

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load(BASE_DIR / "best_defect_resnet18.pth", weights_only=True))
model = model.to(device)
model.eval()

correct_per_class = [0] * len(classes)
total_per_class = [0] * len(classes)

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        for p, l in zip(preds, labels):
            total_per_class[l] += 1
            if p == l:
                correct_per_class[l] += 1

total_correct = sum(correct_per_class)
total_samples = sum(total_per_class)

print(f"\nOverall Test Accuracy: {100 * total_correct / total_samples:.2f}% ({total_correct}/{total_samples})\n")
for i, cls in enumerate(classes):
    acc = 100 * correct_per_class[i] / total_per_class[i]
    print(f"  {cls:15s}: {acc:6.2f}% ({correct_per_class[i]}/{total_per_class[i]})")
