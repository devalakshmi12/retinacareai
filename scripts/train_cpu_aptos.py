from __future__ import annotations
import io, random
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from dr_detection.config import load_config
from dr_detection.models import create_model
from dr_detection.quality import crop_to_retina
from dr_detection.transforms import build_transforms

class ParquetRetinaDataset(Dataset):
    def __init__(self, img_bytes_list, labels, transform):
        self.img_bytes = img_bytes_list
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        raw = self.img_bytes[idx]
        b = raw["bytes"] if isinstance(raw, dict) else raw
        rgb = np.array(Image.open(io.BytesIO(b)).convert("RGB"))
        cropped = Image.fromarray(crop_to_retina(rgb))
        return self.transform(cropped), int(self.labels[idx])

def main():
    torch.manual_seed(42)
    random.seed(42)
    cfg = load_config("configs/efficientnet_b0.json")
    table = pq.read_table("data/raw/hf_aptos/train.parquet", columns=["image", "label_code"])
    imgs = table["image"].to_pylist()
    lbls = [int(x) for x in table["label_code"].to_pylist()]

    idx = list(range(len(lbls)))
    random.shuffle(idx)
    split = int(0.85 * len(idx))
    tr_idx, va_idx = idx[:split], idx[split:]

    train_ds = ParquetRetinaDataset([imgs[i] for i in tr_idx], [lbls[i] for i in tr_idx], build_transforms(cfg.train.image_size, train=True))
    val_ds = ParquetRetinaDataset([imgs[i] for i in va_idx], [lbls[i] for i in va_idx], build_transforms(cfg.train.image_size, train=False))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cfg.model.name, cfg.data.num_classes, pretrained=True, drop_rate=cfg.model.drop_rate).to(device)

    counts = np.bincount([lbls[i] for i in tr_idx], minlength=5).astype(np.float32)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1.0)) ** 0.5, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    out_path = Path("artifacts/efficientnet_b0/best_model.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, 5):
        model.train()
        tr_loss = 0.0
        for step, (x, y) in enumerate(train_loader, 1):
            optimizer.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
            if step % 25 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/4 | Step {step}/{len(train_loader)} | Loss: {tr_loss/step:.4f}", flush=True)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                preds = model(x.to(device)).argmax(dim=1).cpu()
                correct += int((preds == y).sum())
                total += len(y)
        acc = correct / max(total, 1)
        print(f"--> Epoch {epoch} Validation Accuracy: {acc*100:.2f}%", flush=True)
        if acc >= best_acc:
            best_acc = acc
            torch.save({"model_state": model.state_dict(), "val_acc": acc}, out_path)
            print(f"Saved new best_model.pt ({acc*100:.2f}%)", flush=True)

if __name__ == "__main__":
    main()
