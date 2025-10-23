from pathlib import Path
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CKPT_PATH = Path("C:/Users/Елдар/Desktop/pneumonia_project/checkpoints/best.pt")
IMG_PATH = Path("C:/Users/Елдар/Desktop/pneumonia_project/data/test/PNEUMONIA/person1_bacteria_2.jpeg")

def load_model(ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    arch = ckpt.get("arch", "resnet18")

    if arch == "resnet34":
        net = models.resnet34(weights=None)
    elif arch == "resnet50":
        net = models.resnet50(weights=None)
    else:
        net = models.resnet18(weights=None)

    net.fc = nn.Linear(net.fc.in_features, len(ckpt["classes"]))
    net.load_state_dict(ckpt["model"], strict=True)
    net.to(device).eval()

    img_size = ckpt["img_size"]
    classes = ckpt["classes"]

    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return net, tfm, classes

@torch.inference_mode()
def predict(net, tfm, img_path: Path, device):
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        logits = net(x)
        probs = logits.softmax(1).squeeze().tolist()

    idx = int(logits.argmax(1).item())
    return idx, probs[idx]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")

    net, tfm, classes = load_model(CKPT_PATH, device)
    idx, p = predict(net, tfm, IMG_PATH, device)

    print(f"Изображение: {IMG_PATH.name}")
    print(f"Класс: {classes[idx]} (вероятность {p:.3f}) среди {classes}")
