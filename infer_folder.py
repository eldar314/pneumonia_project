from pathlib import Path
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd

DATA_DIR = Path("C:/Users/Елдар/Desktop/pneumonia_project/data/test")
CKPT_PATH = Path("C:/Users/Елдар/Desktop/pneumonia_project/checkpoints/best.pt")
OUT_PATH = Path("C:/Users/Елдар/Desktop/pneumonia_project/preds.csv")

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    arch = ckpt.get("arch", "resnet18")
    net = getattr(models, arch)(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(ckpt["classes"]))
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return net, tfm, ckpt["classes"]

@torch.inference_mode()
def predict(net, tfm, path, device):
    img = Image.open(path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)
    logits = net(x)
    probs = logits.softmax(1).squeeze().tolist()
    idx = int(torch.argmax(logits, dim=1).item())
    return idx, probs[idx]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, tfm, classes = load_model(CKPT_PATH, device)

    results = []
    for img_path in DATA_DIR.rglob("*.*"):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]:
            continue
        idx, prob = predict(net, tfm, img_path, device)
        results.append({"file": str(img_path), "pred_class": classes[idx], "prob": prob})

    df = pd.DataFrame(results)
    df.to_csv(OUT_PATH, index=False)
    print(f"Результаты сохранены: {OUT_PATH}")