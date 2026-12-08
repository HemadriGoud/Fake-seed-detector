import torch, torch.nn as nn
import pandas as pd, numpy as np, cv2, os
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import fbeta_score
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Dataset ──────────────────────────────────────
class SeedDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row["filepath"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)["image"]
        return img, int(row["class_id"])

# ── Augmentation ─────────────────────────────────
train_tf = A.Compose([
    A.Resize(224, 224),
    A.RandomBrightnessContrast(0.3, 0.3, p=0.7),
    A.GaussNoise(var_limit=(10,50), p=0.5),
    A.HueSaturationValue(20, 30, 20, p=0.6),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=30, p=0.5),
    A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2()
])
val_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2()
])

# ── Focal Loss (class imbalance) ─────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()

# ── Model ─────────────────────────────────────────
def build_model():
    model = models.efficientnet_b0(pretrained=True)
    in_f = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_f, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 3)   # 3 classes
    )
    return model

# ── Train ─────────────────────────────────────────
def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using: {device}")

    train_ds = SeedDataset("data/train.csv", train_tf)
    val_ds   = SeedDataset("data/val.csv",   val_tf)
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0)

    model = build_model().to(device)
    criterion = FocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    scaler    = GradScaler()

    best_f05  = 0
    patience  = 0
    os.makedirs("models", exist_ok=True)

    for epoch in range(10): # reduced to 10 for speed
        # ── Training loop ──
        model.train()
        train_loss = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            with autocast():
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            train_loss += loss.item()

        # ── Validation ──
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_dl:
                preds = model(imgs.to(device)).argmax(1).cpu()
                all_preds.extend(preds.numpy())
                all_labels.extend(labels.numpy())

        # F0.5 score
        f05 = fbeta_score(all_labels, all_preds, beta=0.5, average='weighted', zero_division=0)
        scheduler.step()

        print(f"Epoch {epoch+1:02d} | Loss: {train_loss/len(train_dl):.4f} | F0.5: {f05:.4f}")

        if f05 > best_f05:
            best_f05 = f05
            torch.save(model.state_dict(), "models/seeddetect.pt")
            print(f"  [SAVED] best model (F0.5={f05:.4f})")
            patience = 0
        else:
            patience += 1
            if patience >= 3:
                print("Early stopping.")
                break

    print(f"\nTraining done! Best F0.5: {best_f05:.4f}")
    return model

if __name__ == "__main__":
    train()
