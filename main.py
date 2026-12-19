# main.py
import os, cv2, torch, torch.nn as nn
from torchvision import models, transforms
from llm_scheduler import run_agent_llm


CLASSES = ['blurry', 'clean', 'hazy', 'jpeg_compressed', 'low_light', 'noisy']
P = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(P, "outputs")
os.makedirs(OUT, exist_ok=True)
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



def classify_image(path):
    img = cv2.imread(path)
    probs = classify_probs(img)
    label = max(probs, key=probs.get)
    return label, probs[label]



def restore_image(path):
    img = cv2.imread(path)
    if img is None:
        print("Could not read image. Check the path.\n")
        return None
    probs = classify_probs(img)
    restored, plan, source = run_agent_llm(img, classify_probs)
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(OUT, f"{name}_final.png")
    cv2.imwrite(out, restored)
    print("\n---------------- RESULT ----------------")
    print("Input:", path)
    print("Probabilities:", {k: round(v, 3) for k, v in probs.items()})
    print("Plan:", plan, "| made by:", source)
    print("Output:", out)
    print("----------------------------------------\n")
    return out



if __name__ == "__main__":
    print("MAIR-Inspired Image Restoration System")
    print("Type 'exit' to stop.\n")
    while True:
        path = input("Enter image path: ").strip().strip('"')
        if path.lower() == "exit":
            break
        if not os.path.exists(path):
            print("Image not found. Try again.\n")
            continue
        try:
            restore_image(path)
        except Exception as e:
            print("Error:", e)