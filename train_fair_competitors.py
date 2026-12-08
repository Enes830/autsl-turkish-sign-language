"""
Standalone Colab Script: Trains Fair Competing Models on the FULL 226-class AUTSL dataset
(28,142 train / 4,418 val / 3,742 test) without re-training R(2+1)D-18!

Models supported (--model):
  - ft_bilstm : ResNet18 (Fine-Tuned layer3+4) + BiLSTM  [Fastest fair 2D+RNN competitor]
  - r3d18     : R3D-18 (Standard 3x3x3 3D-CNN)           [Fair standard 3D-CNN competitor]
  - both      : Trains both sequentially

How to run on Google Colab (Runtime -> T4 / L4 / A100 GPU):
    !python train_fair_competitors.py --model r3d18 --epochs 10
    # or:
    !python train_fair_competitors.py --model ft_bilstm --epochs 10
    # or both:
    !python train_fair_competitors.py --model both --epochs 10

When finished, download `/content/results/competitors_results.json` into your local
`results/` folder and run:
    .venv/bin/python update_presentation.py
"""
import argparse
import gc
import json
import os
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import R3D_18_Weights, r3d_18

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["ft_bilstm", "r3d18", "both"], default="r3d18")
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=24)
args = parser.parse_args()

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 226
print(f"=== AUTSL 226-Class Fair Competitors ({args.model}, {args.epochs} ep) | Device: {device} ===", flush=True)

os.makedirs("/content/autsl", exist_ok=True)
os.makedirs("/content/autsl_full", exist_ok=True)
os.makedirs("/content/autsl_cache_226", exist_ok=True)
os.makedirs("/content/results", exist_ok=True)

# 1. Download & Cache FULL 226-class AUTSL dataset (skipped if already cached)
if not os.path.exists("/content/autsl_cache_226/test_y.npy"):
    base = "https://huggingface.co/datasets/aipieces/AUTSL/resolve/main"
    for fname in ["train_labels.csv", "validation_labels.csv", "test_labels.csv"]:
        out = f"/content/autsl/{fname}"
        if not os.path.exists(out):
            urllib.request.urlretrieve(f"{base}/{fname}", out)

    zip_path = "/content/autsl/AUTSL.zip"
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 13_000_000_000:
        print("[1/2] Downloading AUTSL.zip (13.2 GB)...", flush=True)
        t0 = time.time()
        subprocess.run(["curl", "-L", "-s", "-S", "-o", zip_path, f"{base}/AUTSL.zip"], check=True)
        print(f"  Downloaded in {time.time()-t0:.1f}s", flush=True)

    splits, wanted = {}, set()
    for split, csv_name in [("train", "train_labels.csv"), ("val", "validation_labels.csv"), ("test", "test_labels.csv")]:
        df = pd.read_csv(f"/content/autsl/{csv_name}", header=None, names=["sample", "class_id"])
        splits[split] = df
        for s in df["sample"]:
            wanted.add(f"AUTSL/{split}/{s}_color.mp4")

    print(f"[1/2] Extracting {len(wanted)} videos (using fast unzip if needed)...", flush=True)
    existing_mp4s = 0
    for root, _, files in os.walk("/content/autsl_full/AUTSL"):
        existing_mp4s += sum(1 for f in files if f.endswith("_color.mp4"))
    if existing_mp4s < len(wanted) - 50:
        t_ex = time.time()
        subprocess.run(["unzip", "-q", "-n", zip_path, "AUTSL/*/*_color.mp4", "-d", "/content/autsl_full"], check=True)
        print(f"  Unzipped color videos in {time.time()-t_ex:.1f}s", flush=True)
    else:
        print(f"  Already extracted ({existing_mp4s} videos), skipping unzip.", flush=True)

    SEQ_LEN, IMG_SIZE = 16, 112

    def read_video_frames(item):
        idx, path, label = item
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return idx, np.zeros((SEQ_LEN, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), label
        idxs = np.linspace(0, max(total - 1, 0), SEQ_LEN, dtype=int)
        idx_set = set(idxs.tolist())
        frames, i = {}, 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if i in idx_set:
                frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            i += 1
        cap.release()
        out = np.zeros((SEQ_LEN, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        for t, fi in enumerate(idxs):
            if fi in frames:
                out[t] = frames[fi]
        return idx, out, label

    for split in ["train", "val", "test"]:
        x_path = f"/content/autsl_cache_226/{split}_X.npy"
        y_path = f"/content/autsl_cache_226/{split}_y.npy"
        if os.path.exists(x_path) and os.path.exists(y_path):
            print(f"  Split '{split}' already cached, skipping.", flush=True)
            continue
        df = splits[split]
        n = len(df)
        t_sp = time.time()
        print(f"  Caching '{split}' ({n} videos)...", flush=True)
        X_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.uint8, shape=(n, SEQ_LEN, IMG_SIZE, IMG_SIZE, 3))
        y_arr = np.zeros((n,), dtype=np.int64)
        tasks = [
            (idx, f"/content/autsl_full/AUTSL/{split}/{r['sample']}_color.mp4", int(r["class_id"]))
            for idx, (_, r) in enumerate(df.iterrows())
        ]
        done = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx, frames_arr, lbl in ex.map(read_video_frames, tasks):
                X_mm[idx] = frames_arr
                y_arr[idx] = lbl
                done += 1
                if done % 2000 == 0 or done == n:
                    print(f"    {split}: {done}/{n} ({done*100/n:.1f}%) — {time.time()-t_sp:.0f}s", flush=True)
        X_mm.flush()
        del X_mm
        np.save(y_path, y_arr)
        gc.collect()
else:
    print("[1/2] Using cached 226-class AUTSL .npy files.", flush=True)

train_X = np.load("/content/autsl_cache_226/train_X.npy", mmap_mode="r")
train_y = np.load("/content/autsl_cache_226/train_y.npy")
val_X = np.load("/content/autsl_cache_226/val_X.npy", mmap_mode="r")
val_y = np.load("/content/autsl_cache_226/val_y.npy")
test_X = np.load("/content/autsl_cache_226/test_X.npy", mmap_mode="r")
test_y = np.load("/content/autsl_cache_226/test_y.npy")

K_MEAN = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
K_STD = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)


class VideoClipDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(np.array(self.X[idx], copy=True)), int(self.y[idx])


tr_loader = DataLoader(VideoClipDataset(train_X, train_y), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
va_loader = DataLoader(VideoClipDataset(val_X, val_y), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
te_loader = DataLoader(VideoClipDataset(test_X, test_y), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)


def prep_batch(xb, mean, std, augment=False):
    x = xb.to(device, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 255.0
    if augment:
        flip_mask = torch.rand(x.shape[0], device=device) < 0.5
        if flip_mask.any():
            x[flip_mask] = torch.flip(x[flip_mask], dims=[4])
        alpha = 0.85 + 0.30 * torch.rand(x.shape[0], 1, 1, 1, 1, device=device)
        beta = -0.06 + 0.12 * torch.rand(x.shape[0], 1, 1, 1, 1, device=device)
        x = (x * alpha + beta).clamp(0.0, 1.0)
    return (x - mean) / std


def topk_acc(logits, targets, k=5):
    topk = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(targets, topk)]))


class BiLSTMAttn(nn.Module):
    def __init__(self, in_dim=512, hidden=256, num_classes=NUM_CLASSES):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3))
        self.lstm = nn.LSTM(256, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(hidden * 2, num_classes))

    def forward(self, x):
        out, _ = self.lstm(self.proj(x))
        w = torch.softmax(self.attn(out), dim=1)
        return self.head((out * w).sum(dim=1))


class FineTunedResNetBiLSTM(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        res = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for name, p in res.named_parameters():
            p.requires_grad = name.startswith("layer3") or name.startswith("layer4")
        res.fc = nn.Identity()
        self.backbone = res
        self.temporal = BiLSTMAttn(in_dim=512, hidden=256, num_classes=num_classes)

    def forward(self, x):
        B, C, T, H, W = x.shape
        frames = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        feats = self.backbone(frames).view(B, T, 512)
        return self.temporal(feats)


def train_model(name, model, backbone_params, head_params, mean, std, save_path, epochs):
    model = model.to(device)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1.5e-4}, {"params": head_params, "lr": 1.5e-3}],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda")
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = 0.0
    t_start = time.time()

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in tr_loader:
            x = prep_batch(xb, mean, std, augment=True)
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
                x = prep_batch(xb, mean, std, augment=False)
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
            torch.save(model.state_dict(), save_path)
        print(
            f"  [{name}] Ep {ep:02d}/{epochs} ({time.time()-t0:.1f}s) | "
            f"Train: {tr_acc*100:.1f}% (loss {tl/tn:.3f}) | Val: {va_acc*100:.1f}% (loss {vl/vn:.3f})",
            flush=True,
        )

    train_time_s = time.time() - t_start
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    logits_no_tta, logits_tta = [], []
    with torch.no_grad():
        for xb, _ in te_loader:
            x = prep_batch(xb, mean, std, augment=False)
            with torch.amp.autocast("cuda"):
                l1 = model(x)
                l2 = model(torch.flip(x, dims=[4]))
            logits_no_tta.append(l1.float().cpu().numpy())
            logits_tta.append((0.5 * (l1 + l2)).float().cpu().numpy())

    logits_no_tta = np.concatenate(logits_no_tta, axis=0)
    logits_tta = np.concatenate(logits_tta, axis=0)
    preds = logits_tta.argmax(1)
    res = {
        "name": name,
        "total_params": int(total_p),
        "trainable_params": int(train_p),
        "best_val_acc": float(best_val),
        "test_top1_no_tta": float(accuracy_score(test_y, logits_no_tta.argmax(1))),
        "test_top1": float(accuracy_score(test_y, preds)),
        "test_top5": float(topk_acc(logits_tta, test_y, 5)),
        "test_f1": float(f1_score(test_y, preds, average="macro")),
        "train_time_s": float(train_time_s),
        "history": hist,
    }
    print(
        f"  => [{name}] DONE in {train_time_s/60:.1f} min | Val: {res['best_val_acc']*100:.2f}% | "
        f"Test Top-1: {res['test_top1']*100:.2f}% (no-TTA: {res['test_top1_no_tta']*100:.2f}%) | "
        f"Top-5: {res['test_top5']*100:.2f}% | F1: {res['test_f1']*100:.2f}%",
        flush=True,
    )
    return res


results_list = []

if args.model in ("ft_bilstm", "both"):
    print("\n[Training] ResNet18 (Fine-Tuned layer3+4) + BiLSTM...", flush=True)
    m_ft2d = FineTunedResNetBiLSTM(num_classes=NUM_CLASSES)
    results_list.append(
        train_model(
            "ResNet18 (FT) + BiLSTM",
            m_ft2d,
            [p for p in m_ft2d.backbone.parameters() if p.requires_grad],
            list(m_ft2d.temporal.parameters()),
            IM_MEAN,
            IM_STD,
            "/content/results/resnet18_ft_bilstm_226_best.pt",
            epochs=args.epochs,
        )
    )
    del m_ft2d
    gc.collect()
    torch.cuda.empty_cache()

if args.model in ("r3d18", "both"):
    print("\n[Training] R3D-18 (Standard 3D-CNN, End-to-End)...", flush=True)
    m_r3d = r3d_18(weights=R3D_18_Weights.DEFAULT)
    m_r3d.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m_r3d.fc.in_features, NUM_CLASSES))
    results_list.append(
        train_model(
            "R3D-18 (Standard 3D)",
            m_r3d,
            [p for n, p in m_r3d.named_parameters() if not n.startswith("fc.")],
            list(m_r3d.fc.parameters()),
            K_MEAN,
            K_STD,
            "/content/results/r3d_18_226_best.pt",
            epochs=args.epochs,
        )
    )

out_path = "/content/results/competitors_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"num_classes": NUM_CLASSES, "models": results_list}, f, indent=2)

print(f"\n=== SAVED: {out_path} ===", flush=True)
print("Download competitors_results.json into your local results/ folder and run:")
print("  .venv/bin/python update_presentation.py")
