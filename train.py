import time, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

BASE_DIR = Path(r"C:\Users\Елдар\Desktop\pneumonia_project")
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"; CKPT_DIR.mkdir(parents=True, exist_ok=True)

img_size   = 224
batch_size = 64
epochs     = 5
lr         = 3e-4
num_workers= 4   

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def ok_ext(path):
    return Path(path).suffix.lower() in {".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp",".ppm",".pgm",".jfif"}

train_tfms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(7),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
val_tfms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def main():
    print("Используемая директория данных:", DATA_DIR)
    seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_ds = datasets.ImageFolder(DATA_DIR/"train", transform=train_tfms, is_valid_file=ok_ext)
    val_ds   = datasets.ImageFolder(DATA_DIR/"val",   transform=val_tfms,   is_valid_file=ok_ext)
    print("Классы:", train_ds.classes)
    print("Размер train:", len(train_ds), " val:", len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers>0))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers>0))

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=="cuda"))  # новый API

    best_acc = 0.0
    for epoch in range(1, epochs+1):
        model.train()
        t0 = time.time()
        run_loss, n = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * x.size(0); n += y.size(0)

        scheduler.step()

        model.eval(); correct=0; total=0; vloss=0.0
        with torch.inference_mode():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                logits = model(x); loss = criterion(logits, y)
                vloss += loss.item() * x.size(0)
                pred = logits.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        val_acc = correct/total; train_loss = run_loss/max(1, n)
        print(f"Эпоха {epoch}/{epochs}: train_loss={train_loss:.4f}, val_loss={(vloss/total):.4f}, val_acc={val_acc:.4f}, time={time.time()-t0:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "classes": train_ds.classes, "img_size": img_size}, CKPT_DIR/"best.pt")
            print(f"Сохранён новый лучший чекпоинт (val_acc={best_acc:.4f})")

    print("Готово. Лучшая точность:", round(best_acc, 4))

if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
