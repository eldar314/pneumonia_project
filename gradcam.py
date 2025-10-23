from pathlib import Path
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2, numpy as np
import os

BASE_DIR = Path("C:/Users/Елдар/Desktop/pneumonia_project")
CKPT_PATH = BASE_DIR / "checkpoints/best.pt"
OUT_DIR = BASE_DIR / "gradcam_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    arch = ckpt.get("arch", "resnet18")
    net = getattr(models, arch)(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(ckpt["classes"]))
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()
    layer = net.layer4[-1]
    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return net, layer, tfm, ckpt["classes"]

def find_image(folder_path, base_name):
    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]:
        candidate = folder_path / f"{base_name}{ext}"
        if candidate.exists():
            return candidate
    return None

def gradcam(net, layer, img_t, device):
    feats, grads = [], []
    def f_hook(_, __, out): feats.append(out.detach())
    def b_hook(_, grad_in, grad_out): grads.append(grad_out[0].detach())
    h1 = layer.register_forward_hook(f_hook)
    h2 = layer.register_full_backward_hook(b_hook)
    net.zero_grad(set_to_none=True)
    out = net(img_t.to(device))
    cls = out.argmax(1).item()
    out[0, cls].backward()
    fmap = feats[0][0].cpu().numpy()
    grad = grads[0][0].cpu().numpy()
    w = grad.mean(axis=(1,2))
    cam = np.maximum((w[:,None,None] * fmap).sum(0), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()
    return cam, cls

def overlay(img_rgb, cam, label, prob):
    h, w = img_rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap((cam_resized*255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(heatmap, 0.35, img_rgb, 0.65, 0)
    text = f"{label}: {prob:.2f}"
    cv2.rectangle(out, (10, 10), (10 + len(text)*10, 40), (0,0,0), -1)
    cv2.putText(out, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    return out

def safe_imwrite(path, image):
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError("cv2.imencode() failed")
    path = str(path)
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, layer, tfm, classes = load_model(CKPT_PATH, device)

    folder = input("Введите папку (NORMAL или PNEUMONIA): ").strip().upper()
    img_name = input("Введите имя изображения (без расширения): ").strip()

    folder_path = BASE_DIR / f"data/test/{folder}"
    img_path = find_image(folder_path, img_name)

    if not img_path:
        print(f"Ошибка: файл {img_name} не найден в {folder_path}")
        input("Нажмите Enter для выхода...")
        raise SystemExit

    print(f"\nОбработка: {img_path.name}")
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0)

    with torch.inference_mode(False):
        cam, cls = gradcam(net, layer, x, device)
        logits = net(x.to(device))
        prob = logits.softmax(1)[0, cls].item()

    img_rgb = np.array(img.resize((x.shape[-1], x.shape[-2])))[:, :, ::-1]
    blended = overlay(img_rgb, cam, classes[cls], prob)

    out_path = OUT_DIR / f"{folder}_{img_name}_gradcam.jpg"
    print("Сохраняю сюда:", out_path)
    safe_imwrite(out_path, blended)
    print(f"\nGrad-CAM сохранён: {out_path}")
    print(f"Класс: {classes[cls]} (вероятность {prob:.3f})")

    try:
        os.startfile(out_path)
    except Exception as e:
        print(f"Не удалось открыть изображение автоматически: {e}")

    input("\nГотово! Нажмите Enter для выхода...")
