"""
Train R(2+1)D-18 end-to-end on the 20-class AUTSL Turkish Sign Language subset.
Runs on Google Colab Tesla T4 GPU with mmap loading, GPU augmentation, and FP16 AMP.
"""
import gc
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

gc.collect()
torch.cuda.empty_cache()
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, flush=True)

train_X = np.load("/content/autsl_cache/train_X.npy", mmap_mode="r")
train_y = np.load("/content/autsl_cache/train_y.npy")
val_X = np.load("/content/autsl_cache/val_X.npy", mmap_mode="r")
val_y = np.load("/content/autsl_cache/val_y.npy")
test_X = np.load("/content/autsl_cache/test_X.npy", mmap_mode="r")
test_y = np.load("/content/autsl_cache/test_y.npy")
NUM_CLASSES = int(max(train_y.max(), val_y.max(), test_y.max())) + 1
print(f"Loaded datasets: train={train_X.shape}, val={val_X.shape}, test={test_X.shape}, num_classes={NUM_CLASSES}", flush=True)

K_MEAN = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
K_STD = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)


class VideoClipDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(np.array(self.X[idx], copy=True)), int(self.y[idx])


tr_loader = DataLoader(VideoClipDataset(train_X, train_y), batch_size=24, shuffle=True, num_workers=0, pin_memory=True)
va_loader = DataLoader(VideoClipDataset(val_X, val_y), batch_size=24, shuffle=False, num_workers=0, pin_memory=True)
te_loader = DataLoader(VideoClipDataset(test_X, test_y), batch_size=24, shuffle=False, num_workers=0, pin_memory=True)


def prep_batch(xb, augment=False):
    x = xb.to(device, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 255.0
    if augment:
        flip_mask = torch.rand(x.shape[0], device=device) < 0.5
        if flip_mask.any():
            x[flip_mask] = torch.flip(x[flip_mask], dims=[4])
        alpha = 0.85 + 0.30 * torch.rand(x.shape[0], 1, 1, 1, 1, device=device)
        beta = -0.06 + 0.12 * torch.rand(x.shape[0], 1, 1, 1, 1, device=device)
        x = (x * alpha + beta).clamp(0.0, 1.0)
    return (x - K_MEAN) / K_STD


model = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT)
model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, NUM_CLASSES))
model = model.to(device)

backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
head_params = list(model.fc.parameters())
opt = torch.optim.AdamW(
    [
        {"params": backbone_params, "lr": 1.5e-4},
        {"params": head_params, "lr": 1.5e-3},
    ],
    weight_decay=1e-2,
)

EPOCHS = 14
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.amp.GradScaler("cuda")

os.makedirs("/content/results", exist_ok=True)
hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val = 0.0
t_start = time.time()

for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    tl, tc, tn = 0.0, 0, 0
    for xb, yb in tr_loader:
        x = prep_batch(xb, augment=True)
        yb = yb.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = model(x)
            loss = crit(logits, yb)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tl += loss.item() * len(yb)
        tc += (logits.argmax(1) == yb).sum().item()
        tn += len(yb)
    sched.step()

    model.eval()
    vl, vc, vn = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in va_loader:
            x = prep_batch(xb, augment=False)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = crit(logits, yb)
            vl += loss.item() * len(yb)
            vc += (logits.argmax(1) == yb).sum().item()
            vn += len(yb)

    tr_acc, va_acc = tc / tn, vc / vn
    hist["train_loss"].append(tl / tn)
    hist["val_loss"].append(vl / vn)
    hist["train_acc"].append(tr_acc)
    hist["val_acc"].append(va_acc)
    if va_acc > best_val:
        best_val = va_acc
        torch.save(model.state_dict(), "/content/results/r2plus1d_18_best.pt")
    print(
        f"Epoch {ep:02d}/{EPOCHS} ({time.time()-t0:.1f}s) | "
        f"Train Loss: {tl/tn:.3f} Acc: {tr_acc*100:.1f}% | "
        f"Val Loss: {vl/vn:.3f} Acc: {va_acc*100:.1f}%",
        flush=True,
    )

# Evaluate best checkpoint on official AUTSL test set (with horizontal flip TTA)
model.load_state_dict(torch.load("/content/results/r2plus1d_18_best.pt", map_location=device))
model.eval()
all_logits = []
with torch.no_grad():
    for xb, _ in te_loader:
        x = prep_batch(xb, augment=False)
        with torch.amp.autocast("cuda"):
            l1 = model(x)
            l2 = model(torch.flip(x, dims=[4]))
            logits = (l1 + l2) * 0.5
        all_logits.append(logits.float().cpu().numpy())

logits = np.concatenate(all_logits, axis=0)
preds = logits.argmax(1)
top1 = accuracy_score(test_y, preds)
topk = np.argsort(-logits, axis=1)[:, :5]
top5 = float(np.mean([t in row for t, row in zip(test_y, topk)]))
f1 = f1_score(test_y, preds, average="macro")
elapsed = time.time() - t_start

print(
    f"\n[r2plus1d_18] DONE in {elapsed:.1f}s | Best Val Acc: {best_val*100:.2f}% | "
    f"Test Top-1: {top1*100:.2f}% | Test Top-5: {top5*100:.2f}% | Macro F1: {f1*100:.2f}%",
    flush=True,
)

res = {
    "name": "r2plus1d_18",
    "best_val_acc": best_val,
    "test_top1": top1,
    "test_top5": top5,
    "test_f1": f1,
    "train_time_s": elapsed,
    "history": hist,
    "preds": preds.tolist(),
    "test_y": test_y.tolist(),
}
with open("/content/results/r2plus1d_results.json", "w") as f:
    json.dump(res, f)
