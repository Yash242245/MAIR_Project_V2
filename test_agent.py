# test_agent.py
import os, cv2, torch, torch.nn as nn
from torchvision import models, transforms
from llm_scheduler import run_agent_llm

CLASSES = ['blurry', 'clean', 'hazy', 'jpeg_compressed', 'low_light', 'noisy']
P = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 6))
model.load_state_dict(torch.load(os.path.join(P, "models", "degradation_classifier.pth"), map_location=device))
model.to(device).eval()

tf = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def classify_probs(img):
    x = tf(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].cpu().numpy()
    return {c: float(v) for c, v in zip(CLASSES, p)}

folder = os.path.join(P, "dataset_split", "test", "noisy")
img = cv2.imread(os.path.join(folder, sorted(os.listdir(folder))[0]))
restored, plan, source = run_agent_llm(img, classify_probs)
print("Probabilities:", classify_probs(img))
print("Plan:", plan, "| made by:", source)
os.makedirs(os.path.join(P, "results"), exist_ok=True)
cv2.imwrite(os.path.join(P, "results", "test_restored.png"), restored)