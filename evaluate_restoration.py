import os, warnings, cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models, transforms
from tools import calculate_metrics
from agent import schedule, expert
from llm_scheduler import llm_plan
from degradations import degrade, center_crop_resize


warnings.filterwarnings("ignore")
P = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR = os.path.join(P, "dataset_split", "test", "clean")
MODEL_PATH = os.path.join(P, "models", "degradation_classifier.pth")
RESULTS = os.path.join(P, "results")
os.makedirs(RESULTS, exist_ok=True)


CLASSES = ['blurry', 'clean', 'hazy', 'jpeg_compressed', 'low_light', 'noisy']
SIZE, N_IMAGES = 224, 20
COLS = ["image", "true_class", "method", "plan", "source",
        "psnr_before", "ssim_before", "psnr_after", "ssim_after"]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 6))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()


tf = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])



def classify_probs(img):
    x = tf(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].cpu().numpy()
    return {c: float(v) for c, v in zip(CLASSES, p)}



def restore(img, plan):
    out = img.copy()
    for d in plan:
        out, _ = expert(out, d, classify_probs)
    return out



files = sorted(f for f in os.listdir(CLEAN_DIR)
               if f.lower().endswith((".png", ".jpg", ".jpeg")))[:N_IMAGES]
rows = []
for i, f in enumerate(files):
    gt = center_crop_resize(cv2.imread(os.path.join(CLEAN_DIR, f)), SIZE)
    for k, kind in enumerate(CLASSES):
        deg = degrade(gt, kind, np.random.default_rng(1000 + i * 10 + k))
        probs = classify_probs(deg)
        p0, s0 = calculate_metrics(gt, deg)
        for method in ("rule", "llm"):
            if method == "rule":
                plan, src = schedule(probs), "rule"
            else:
                plan, src = llm_plan(probs)
            p1, s1 = calculate_metrics(gt, restore(deg, plan))
            rows.append([f, kind, method, "+".join(plan), src, p0, s0, p1, s1])
    print(f"Processed {i + 1}/{len(files)}")
    pd.DataFrame(rows, columns=COLS).to_csv(
        os.path.join(RESULTS, "partial_rows.csv"), index=False)


df = pd.DataFrame(rows, columns=COLS)
df = df.replace([np.inf, -np.inf], np.nan)
df["psnr_gain"] = df.psnr_after - df.psnr_before
df["ssim_gain"] = df.ssim_after - df.ssim_before
df.to_csv(os.path.join(RESULTS, "restoration_metrics_all.csv"), index=False)


summary = df.groupby(["method", "true_class"])[
    ["psnr_before", "psnr_after", "psnr_gain", "ssim_before", "ssim_after", "ssim_gain"]
].mean().round(4)
summary.to_csv(os.path.join(RESULTS, "restoration_summary.csv"))
print(summary.to_string())


rule = df[df.method == "rule"].copy()
rule["plan"] = rule.plan.fillna("")
rule["hit"] = [(t in p.split("+")) if t != "clean" else (p == "")
               for t, p in zip(rule.true_class, rule.plan)]
print("\nDetection rate (clean = correctly left alone):")
print(rule.groupby("true_class")["hit"].mean().round(2).to_string())


llm = df[df.method == "llm"].reset_index(drop=True)
rl = df[df.method == "rule"].reset_index(drop=True)
ok = llm.source == "llm"
print("\nLLM plans used:", int(ok.sum()), "/", len(llm))
print("Fallbacks:", int((llm.source == "fallback").sum()),
      "| skipped:", int((llm.source == "skipped").sum()))
if ok.any():
    agree = llm.plan.fillna("") == rl.plan.fillna("")
    print("Plan agreement with rule (LLM rows only):", round(float(agree[ok].mean()), 4))
    print("Mean PSNR diff (LLM-rule):", round(float((llm.psnr_after - rl.psnr_after)[ok].mean()), 4))
    print("Mean SSIM diff (LLM-rule):", round(float((llm.ssim_after - rl.ssim_after)[ok].mean()), 5))
else:
    print("No successful LLM plans; nothing to compare.")