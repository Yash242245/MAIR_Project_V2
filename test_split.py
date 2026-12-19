import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

TEST_DIR = r"G:\My Drive\MAIR_Project_V2\dataset_split\test"      # change to your test folder
CKPT = "models/degradation_classifier.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 6))
model.load_state_dict(torch.load(CKPT, map_location=device))
model = model.to(device).eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
ds = datasets.ImageFolder(TEST_DIR, transform=tf)
loader = DataLoader(ds, batch_size=32, shuffle=False)
print("classes:", ds.classes, "| test images:", len(ds))

correct = total = 0
with torch.no_grad():
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
print(f"test accuracy: {correct / total:.4f} ({correct}/{total})")