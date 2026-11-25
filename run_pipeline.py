"""
End-to-end Deep Learning Pipeline for Turkish Sign Language (AUTSL, 20 everyday signs).
Trains & compares:
  1. ResNet18 (frozen) + BiLSTM + Temporal Attention
  2. ResNet18 (frozen) + Temporal Transformer
  3. R(2+1)D-18 (Kinetics-400 pretrained, end-to-end fine-tuned 3D-CNN)
Generates publication-ready charts and saves the best model weights.
"""
import gc
import json
import os
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"=== AUTSL Pipeline Starting | Device: {device} ===", flush=True)

SELECTED_CLASSES = [
    173,  # selam
    196,  # tesekkur
    65,   # evet
    86,   # hayir
    186,  # tamam
    151,  # ozur_dilemek
    211,  # yardim
    14,   # anne
    20,   # baba
    8,    # aile
    15,   # arkadas
    144,  # okul
    64,   # ev
    52,   # doktor
    114,  # kitap
    193,  # telefon
    217,  # yemek
    38,   # cay
    179,  # sevmek
    100,  # iyi
]
orig2new = {c: i for i, c in enumerate(SELECTED_CLASSES)}

os.makedirs("/content/autsl", exist_ok=True)
os.makedirs("/content/autsl_sub", exist_ok=True)
os.makedirs("/content/autsl_cache", exist_ok=True)
os.makedirs("/content/results", exist_ok=True)

# 1. Download metadata CSVs & AUTSL.zip
base = "https://huggingface.co/datasets/aipieces/AUTSL/resolve/main"
for fname in ["SignList_ClassId_TR_EN.csv", "train_labels.csv", "validation_labels.csv", "test_labels.csv"]:
    out = f"/content/autsl/{fname}"
    if not os.path.exists(out):
        urllib.request.urlretrieve(f"{base}/{fname}", out)

signs = pd.read_csv("/content/autsl/SignList_ClassId_TR_EN.csv")
sign_map = {int(r.ClassId): {"tr": r.TR, "en": r.EN} for _, r in signs.iterrows()}
label_meta = [
    {"id": i, "autsl_id": c, "tr": sign_map[c]["tr"], "en": sign_map[c]["en"]}
    for i, c in enumerate(SELECTED_CLASSES)
]
with open("/content/results/labels.json", "w", encoding="utf-8") as f:
    json.dump(label_meta, f, indent=2, ensure_ascii=False)
class_names_tr = [m["tr"] for m in label_meta]

zip_path = "/content/autsl/AUTSL.zip"
if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 13_000_000_000:
    print("[1/5] Downloading AUTSL.zip (13.2 GB)...", flush=True)
    t0 = time.time()
    subprocess.run(["curl", "-L", "-s", "-S", "-o", zip_path, f"{base}/AUTSL.zip"], check=True)
    print(f"[1/5] Downloaded AUTSL.zip in {time.time()-t0:.1f}s", flush=True)

# 2. Extract 20-class subset videos
splits = {}
wanted = set()
for split, csv_name in [("train", "train_labels.csv"), ("val", "validation_labels.csv"), ("test", "test_labels.csv")]:
    df = pd.read_csv(f"/content/autsl/{csv_name}", header=None, names=["sample", "class_id"])
    df = df[df["class_id"].isin(orig2new)].reset_index(drop=True)
    splits[split] = df
    for s in df["sample"]:
        wanted.add(f"AUTSL/{split}/{s}_color.mp4")

if not os.path.exists("/content/autsl_cache/test_y.npy"):
    print(f"[2/5] Extracting {len(wanted)} videos...", flush=True)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name in wanted:
                dst = os.path.join("/content/autsl_sub", name)
                if not os.path.exists(dst):
                    z.extract(name, "/content/autsl_sub")
    print(f"[2/5] Extracted videos in {time.time()-t0:.1f}s", flush=True)

    SEQ_LEN, IMG_SIZE = 16, 112

    def read_video_frames(args):
        path, label = args
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return np.zeros((SEQ_LEN, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), label
        idxs = np.linspace(0, max(total - 1, 0), SEQ_LEN, dtype=int)
        idx_set = set(idxs.tolist())
        frames = {}
        i = 0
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
        return out, label

    for split in ["train", "val", "test"]:
        t0 = time.time()
        df = splits[split]
        tasks = [
            (f"/content/autsl_sub/AUTSL/{split}/{r['sample']}_color.mp4", orig2new[int(r["class_id"])])
            for _, r in df.iterrows()
        ]
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(read_video_frames, tasks))
        X = np.stack([r[0] for r in results], axis=0)
        y = np.array([r[1] for r in results], dtype=np.int64)
        np.save(f"/content/autsl_cache/{split}_X.npy", X)
        np.save(f"/content/autsl_cache/{split}_y.npy", y)
        print(f"  Cached {split}: X={X.shape} in {time.time()-t0:.1f}s", flush=True)
        del X, results
        gc.collect()

train_X = np.load("/content/autsl_cache/train_X.npy", mmap_mode="r")
train_y = np.load("/content/autsl_cache/train_y.npy")
val_X = np.load("/content/autsl_cache/val_X.npy", mmap_mode="r")
val_y = np.load("/content/autsl_cache/val_y.npy")
test_X = np.load("/content/autsl_cache/test_X.npy", mmap_mode="r")
test_y = np.load("/content/autsl_cache/test_y.npy")

def topk_acc(logits, targets, k=5):
    topk = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(targets, topk)]))

# 3. Models 1 & 2: Frozen ResNet18 + BiLSTM / Transformer
print("[3/5] Extracting ResNet18 features & training BiLSTM + Transformer baselines...", flush=True)
backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
backbone.fc = nn.Identity()
backbone = backbone.to(device).eval()
im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

@torch.no_grad()
def extract_feats(X_mm, flip=False, bs=32):
    N, T, H, W, C = X_mm.shape
    feats = np.zeros((N, T, 512), dtype=np.float32)
    for i in range(0, N, bs):
        batch = torch.from_numpy(np.array(X_mm[i:i+bs], copy=True)).to(device, non_blocking=True)
        if flip:
            batch = torch.flip(batch, dims=[3])
        B = batch.shape[0]
        batch = batch.permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W).float() / 255.0
        batch = (batch - im_mean) / im_std
        with torch.amp.autocast("cuda"):
            f = backbone(batch)
        feats[i:i+bs] = f.float().view(B, T, 512).cpu().numpy()
    return feats

train_f = np.concatenate([extract_feats(train_X, False), extract_feats(train_X, True)], axis=0)
train_y_f = np.concatenate([train_y, train_y], axis=0)
val_f = extract_feats(val_X, False)
test_f = extract_feats(test_X, False)
del backbone
torch.cuda.empty_cache()

class BiLSTMAttn(nn.Module):
    def __init__(self, in_dim=512, hidden=256, num_classes=20):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3))
        self.lstm = nn.LSTM(256, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(hidden * 2, num_classes))

    def forward(self, x):
        h = self.proj(x)
        out, _ = self.lstm(h)
        w = torch.softmax(self.attn(out), dim=1)
        return self.head((out * w).sum(dim=1))

class TemporalTransformer(nn.Module):
    def __init__(self, in_dim=512, d_model=256, nhead=8, num_layers=2, num_classes=20, seq_len=16):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.3))
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=512, dropout=0.3, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.4), nn.Linear(d_model, num_classes))

    def forward(self, x):
        out = self.encoder(self.proj(x) + self.pos)
        w = torch.softmax(self.attn(out), dim=1)
        return self.head((out * w).sum(dim=1))

def train_feat_model(name, model, epochs=35, lr=1e-3, bs=64):
    model = model.to(device)
    tr_l = DataLoader(TensorDataset(torch.from_numpy(train_f), torch.from_numpy(train_y_f)), batch_size=bs, shuffle=True)
    va_l = DataLoader(TensorDataset(torch.from_numpy(val_f), torch.from_numpy(val_y)), batch_size=bs)
    te_l = DataLoader(TensorDataset(torch.from_numpy(test_f), torch.from_numpy(test_y)), batch_size=bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state = 0.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in tr_l:
            xb, yb = xb.to(device) + 0.03 * torch.randn_like(xb.to(device)), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(yb)
            tc += (logits.argmax(1) == yb).sum().item()
            tn += len(yb)
        sched.step()
        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_l:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl += crit(logits, yb).item() * len(yb)
                vc += (logits.argmax(1) == yb).sum().item()
                vn += len(yb)
        hist["train_loss"].append(tl / tn)
        hist["val_loss"].append(vl / vn)
        hist["train_acc"].append(tc / tn)
        hist["val_acc"].append(vc / vn)
        if vc / vn > best_val:
            best_val = vc / vn
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = np.concatenate([model(xb.to(device)).cpu().numpy() for xb, _ in te_l], axis=0)
    preds = logits.argmax(1)
    res = {
        "name": name,
        "best_val_acc": float(best_val),
        "test_top1": float(accuracy_score(test_y, preds)),
        "test_top5": float(topk_acc(logits, test_y, 5)),
        "test_f1": float(f1_score(test_y, preds, average="macro")),
        "train_time_s": float(time.time() - t0),
        "history": hist,
    }
    print(f"  [{name}] Val: {res['best_val_acc']*100:.2f}% | Test Top-1: {res['test_top1']*100:.2f}% | Top-5: {res['test_top5']*100:.2f}% | F1: {res['test_f1']*100:.2f}%", flush=True)
    return res

res_bilstm = train_feat_model("ResNet18 + BiLSTM", BiLSTMAttn(), epochs=35, lr=1e-3)
res_trans = train_feat_model("ResNet18 + Transformer", TemporalTransformer(), epochs=35, lr=5e-4)
del train_f, val_f, test_f
gc.collect()
torch.cuda.empty_cache()

# 4. Model 3: End-to-End Fine-Tuned R(2+1)D-18
print("[4/5] Fine-tuning R(2+1)D-18 end-to-end on T4 GPU...", flush=True)
K_MEAN = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
K_STD = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

class VideoClipDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y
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
model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 20))
model = model.to(device)

backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
opt = torch.optim.AdamW([
    {"params": backbone_params, "lr": 1.5e-4},
    {"params": list(model.fc.parameters()), "lr": 1.5e-3},
], weight_decay=1e-2)

EPOCHS = 12
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.amp.GradScaler("cuda")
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
    print(f"  Epoch {ep:02d}/{EPOCHS} ({time.time()-t0:.1f}s) | Train: {tr_acc*100:.1f}% (loss {tl/tn:.3f}) | Val: {va_acc*100:.1f}% (loss {vl/vn:.3f})", flush=True)

model.load_state_dict(torch.load("/content/results/r2plus1d_18_best.pt", map_location=device))
model.eval()
all_logits = []
with torch.no_grad():
    for xb, _ in te_loader:
        x = prep_batch(xb, augment=False)
        with torch.amp.autocast("cuda"):
            logits = 0.5 * (model(x) + model(torch.flip(x, dims=[4])))
        all_logits.append(logits.float().cpu().numpy())

logits = np.concatenate(all_logits, axis=0)
preds = logits.argmax(1)
res_r21d = {
    "name": "R(2+1)D-18 (End-to-End)",
    "best_val_acc": float(best_val),
    "test_top1": float(accuracy_score(test_y, preds)),
    "test_top5": float(topk_acc(logits, test_y, 5)),
    "test_f1": float(f1_score(test_y, preds, average="macro")),
    "train_time_s": float(time.time() - t_start),
    "history": hist,
}
print(f"  [R(2+1)D-18] Val: {res_r21d['best_val_acc']*100:.2f}% | Test Top-1: {res_r21d['test_top1']*100:.2f}% | Top-5: {res_r21d['test_top5']*100:.2f}% | F1: {res_r21d['test_f1']*100:.2f}%", flush=True)

# 5. Generate Charts & Summary JSON
print("[5/5] Generating presentation charts...", flush=True)
sns.set_theme(style="whitegrid", font_scale=1.05)

# Chart 1: Model Comparison Bar Chart
fig, ax = plt.subplots(figsize=(9, 5), dpi=180)
m_names = [res_bilstm["name"], res_trans["name"], res_r21d["name"]]
top1s = [res_bilstm["test_top1"]*100, res_trans["test_top1"]*100, res_r21d["test_top1"]*100]
top5s = [res_bilstm["test_top5"]*100, res_trans["test_top5"]*100, res_r21d["test_top5"]*100]
f1s = [res_bilstm["test_f1"]*100, res_trans["test_f1"]*100, res_r21d["test_f1"]*100]
x = np.arange(len(m_names))
w = 0.25
b1 = ax.bar(x - w, top1s, w, label="Test Top-1 Accuracy (%)", color="#2563eb")
b2 = ax.bar(x, top5s, w, label="Test Top-5 Accuracy (%)", color="#10b981")
b3 = ax.bar(x + w, f1s, w, label="Macro F1-Score (%)", color="#f59e0b")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h), ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(m_names, fontweight="bold")
ax.set_ylim(0, 112)
ax.set_ylabel("Score (%)")
ax.set_title("AUTSL (20 Turkish Signs) — Signer-Independent Test Comparison", fontweight="bold", pad=12)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("/content/results/model_comparison.png", dpi=180)
plt.close()

# Chart 2: R(2+1)D-18 Training & Validation Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=180)
ep_x = list(range(1, EPOCHS + 1))
ax1.plot(ep_x, hist["train_loss"], "-o", label="Train Loss", color="#2563eb", lw=2)
ax1.plot(ep_x, hist["val_loss"], "-s", label="Val Loss", color="#ef4444", lw=2)
ax1.set_title("R(2+1)D-18 Loss Curves", fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-Entropy Loss")
ax1.legend()

ax2.plot(ep_x, [a*100 for a in hist["train_acc"]], "-o", label="Train Acc (%)", color="#2563eb", lw=2)
ax2.plot(ep_x, [a*100 for a in hist["val_acc"]], "-s", label="Val Acc (%)", color="#10b981", lw=2)
ax2.set_title("R(2+1)D-18 Accuracy Curves", fontweight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_ylim(0, 105)
ax2.legend()
plt.tight_layout()
plt.savefig("/content/results/training_curves.png", dpi=180)
plt.close()

# Chart 3: Confusion Matrix
cm = confusion_matrix(test_y, preds)
fig, ax = plt.subplots(figsize=(11, 9), dpi=180)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names_tr, yticklabels=class_names_tr, ax=ax, cbar_kws={"label": "Count"})
ax.set_xlabel("Predicted Turkish Sign", fontweight="bold")
ax.set_ylabel("True Turkish Sign", fontweight="bold")
ax.set_title(f"R(2+1)D-18 Confusion Matrix on AUTSL Test Set (Top-1: {res_r21d['test_top1']*100:.1f}%)", fontweight="bold", pad=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("/content/results/confusion_matrix.png", dpi=180)
plt.close()

# Chart 4: Per-class F1 Bar Chart
rep = classification_report(test_y, preds, target_names=class_names_tr, output_dict=True, zero_division=0)
per_class_f1 = [(c, rep[c]["f1-score"] * 100) for c in class_names_tr]
per_class_f1.sort(key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(9, 6.5), dpi=180)
labels_sorted = [t[0] for t in per_class_f1]
vals_sorted = [t[1] for t in per_class_f1]
colors = ["#ef4444" if v < 60 else "#f59e0b" if v < 80 else "#10b981" for v in vals_sorted]
bars = ax.barh(labels_sorted, vals_sorted, color=colors)
for bar, v in zip(bars, vals_sorted):
    ax.text(min(v + 1.2, 102), bar.get_y() + bar.get_height()/2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
ax.set_xlim(0, 112)
ax.set_xlabel("F1-Score (%)")
ax.set_title("Per-Sign Test F1-Score — R(2+1)D-18 (20 Turkish Signs)", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("/content/results/per_class_f1.png", dpi=180)
plt.close()

summary = {
    "dataset": "AUTSL (Ankara University Turkish Sign Language)",
    "num_classes": 20,
    "splits": {"train": int(len(train_y)), "val": int(len(val_y)), "test": int(len(test_y))},
    "models": [res_bilstm, res_trans, res_r21d],
    "per_class_f1": {c: round(rep[c]["f1-score"] * 100, 2) for c in class_names_tr},
}
with open("/content/results/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

with open("/content/results/DONE", "w") as f:
    f.write("OK\n")

print("=== ALL DONE! Results saved to /content/results ===", flush=True)
