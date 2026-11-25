"""
Test the trained R(2+1)D-18 Turkish Sign Language model on any .mp4 video(s).

Usage:
    python3 test_video.py                        # tests all videos in test_samples/
    python3 test_video.py path/to/my_video.mp4   # tests a specific video
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18

PROJ = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(PROJ, "results", "r2plus1d_18_best.pt")
LABELS_PATH = os.path.join(PROJ, "results", "labels.json")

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


def load_clip(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Could not read frames from {video_path}")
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
    out = np.zeros((SEQ_LEN, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for t, fi in enumerate(idxs):
        if fi in frames:
            out[t] = frames[fi]
    clip = np.transpose(out / 255.0, (3, 0, 1, 2))  # (C, T, H, W)
    return (clip - K_MEAN) / K_STD


def main():
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    device = get_device()
    model = r2plus1d_18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, len(labels)))
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.to(device).eval()

    paths = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(PROJ, "test_samples", "*.mp4")))
    if not paths:
        print("No videos found. Pass a video path or place .mp4 files in test_samples/.")
        return

    print(f"Loaded R(2+1)D-18 on {device} | Testing {len(paths)} unseen video(s):\n")
    for p in paths:
        clip = load_clip(p)
        x = torch.from_numpy(clip).unsqueeze(0).to(device)
        with torch.no_grad():
            # Test-time augmentation (original + horizontal flip)
            logits = 0.5 * (model(x) + model(torch.flip(x, dims=[4])))
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        top3 = np.argsort(-probs)[:3]
        print(f"Video: {os.path.basename(p)}")
        for rank, idx in enumerate(top3, 1):
            print(f"  {rank}. {labels[idx]['tr']:14s} ({labels[idx]['en']:10s}) — {probs[idx]*100:.1f}%")
        print()


if __name__ == "__main__":
    main()
