"""
3D Spatiotemporal Grad-CAM Visualization for R(2+1)D-18 on Turkish Sign Language (AUTSL).
Generates a publication-ready visual explanation grid showing WHERE the 3D-CNN attends
(hands, arms, face) across key frames of unseen signer-independent test videos.

Usage:
    .venv/bin/python gradcam_visualize.py
    .venv/bin/python gradcam_visualize.py test_samples/test_1_anne_signer27_sample526.mp4
"""
import glob
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import r2plus1d_18

PROJ = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(PROJ, "results", "r2plus1d_18_best.pt")
LABELS_PATH = os.path.join(PROJ, "results", "labels.json")
OUT_PATH = os.path.join(PROJ, "results", "gradcam_examples.png")

SEQ_LEN = 16
IMG_SIZE = 112
K_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(3, 1, 1, 1)
K_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(3, 1, 1, 1)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_video_raw_and_tensor(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Could not read frames from {video_path}")
    idxs = np.linspace(0, max(total - 1, 0), SEQ_LEN, dtype=int)
    idx_set = set(idxs.tolist())
    raw_frames = {}
    resized_frames = {}
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i in idx_set:
            rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_frames[i] = cv2.resize(rgb_full, (224, 224), interpolation=cv2.INTER_AREA)
            resized_frames[i] = cv2.resize(rgb_full, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()

    raw_out = np.zeros((SEQ_LEN, 224, 224, 3), dtype=np.uint8)
    small_out = np.zeros((SEQ_LEN, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for t, fi in enumerate(idxs):
        if fi in raw_frames:
            raw_out[t] = raw_frames[fi]
            small_out[t] = resized_frames[fi]

    clip = np.transpose(small_out / 255.0, (3, 0, 1, 2))
    clip = (clip - K_MEAN) / K_STD
    return raw_out, torch.from_numpy(clip).unsqueeze(0)


class GradCAM3D:
    """Computes 3D spatiotemporal Grad-CAM on the final residual stage (layer4)."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.activations = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(logits.argmax(dim=1).item())
        conf = float(probs[0, pred_idx].item())

        score = logits[0, pred_idx]
        score.backward()

        # Global average pool gradients over (T', H', W') -> channel weights
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)  # (1, C, 1, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, T', H', W')
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(SEQ_LEN, 224, 224), mode="trilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()  # (SEQ_LEN, 224, 224)

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam, pred_idx, conf


def overlay_heatmap(rgb_frame, cam_2d, alpha=0.45):
    heat_uint8 = np.uint8(255 * np.clip(cam_2d, 0, 1))
    heat_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_frame.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def main():
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    device = get_device()
    model = r2plus1d_18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, len(labels)))
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.to(device).eval()

    cam_extractor = GradCAM3D(model, model.layer4)

    paths = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(PROJ, "test_samples", "*.mp4")))
    if not paths:
        raise RuntimeError("No .mp4 videos found in test_samples/.")

    key_frames = [2, 6, 10, 14]  # Start, early-mid, late-mid, end of sign
    n_rows = len(paths)
    n_cols = len(key_frames)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.3 * n_rows), dpi=180)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, p in enumerate(paths):
        raw_frames, tensor = load_video_raw_and_tensor(p)
        cam_3d, pred_idx, conf = cam_extractor(tensor.to(device))
        pred_tr = labels[pred_idx]["tr"]
        pred_en = labels[pred_idx]["en"]
        fname = os.path.basename(p)
        print(f"Grad-CAM: {fname} -> {pred_tr} ({pred_en}) [{conf*100:.1f}%]")

        for c, f_idx in enumerate(key_frames):
            ax = axes[r, c]
            vis = overlay_heatmap(raw_frames[f_idx], cam_3d[f_idx], alpha=0.45)
            ax.imshow(vis)
            ax.axis("off")
            if r == 0:
                ax.set_title(f"Frame {f_idx + 1}/{SEQ_LEN}", fontsize=11, fontweight="bold")
            if c == 0:
                ax.text(
                    -12, 112,
                    f"Pred: {pred_tr.upper()}\n({pred_en})\nConf: {conf*100:.1f}%",
                    va="center", ha="right", fontsize=10, fontweight="bold", color="#0f172a",
                )

    fig.suptitle(
        "R(2+1)D-18 Spatiotemporal 3D Grad-CAM on Unseen Signer-Independent Test Videos",
        fontsize=13, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0.12, 0.0, 1.0, 0.96])
    plt.savefig(OUT_PATH, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved Grad-CAM visualization to {OUT_PATH}")


if __name__ == "__main__":
    main()
