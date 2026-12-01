"""
Test the trained R(2+1)D-18 Turkish Sign Language model on unseen .mp4 video(s).
Supports both fast CLI evaluation (with No-TTA vs With-TTA ablation & latency)
and an interactive side-by-side OpenCV presentation GUI (--gui).

Usage:
    .venv/bin/python test_video.py                             # CLI test on test_samples/
    .venv/bin/python test_video.py --gui                       # Interactive presentation player
    .venv/bin/python test_video.py path/to/video.mp4 --gui     # Specific video in GUI
"""
import argparse
import glob
import json
import os
import time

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


def infer_video(model, video_path, device):
    clip = load_clip(video_path)
    x = torch.from_numpy(clip).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits_single = model(x)
        probs_single = torch.softmax(logits_single, dim=1)[0].cpu().numpy()
        logits_tta = 0.5 * (logits_single + model(torch.flip(x, dims=[4])))
        probs_tta = torch.softmax(logits_tta, dim=1)[0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return probs_single, probs_tta, latency_ms


def play_gui(video_path, probs_tta, latency_ms, labels):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    delay = max(int(1000 / fps), 20)
    top3 = np.argsort(-probs_tta)[:3]
    fname = os.path.basename(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        vid = cv2.resize(frame, (480, 480))
        panel = np.full((480, 420, 3), (15, 23, 42), dtype=np.uint8)

        cv2.putText(panel, "AUTSL Unseen Test Demo", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (96, 165, 250), 2, cv2.LINE_AA)
        cv2.putText(panel, f"File: {fname[:34]}", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.putText(panel, f"R(2+1)D-18 + Flip TTA ({latency_ms:.0f} ms)", (20, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)

        best = labels[top3[0]]
        cv2.putText(panel, f"PREDICTION: {best['tr'].upper()}", (20, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (34, 197, 94), 2, cv2.LINE_AA)
        cv2.putText(panel, f"English: {best['en']}  |  Conf: {probs_tta[top3[0]]*100:.1f}%", (20, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)

        cv2.putText(panel, "Top-3 Class Probabilities:", (20, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1, cv2.LINE_AA)
        for rank, idx in enumerate(top3):
            p = float(probs_tta[idx])
            y_pos = 266 + rank * 52
            txt = f"{rank+1}. {labels[idx]['tr']} ({labels[idx]['en']}) - {p*100:.1f}%"
            cv2.putText(panel, txt, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (248, 250, 252), 1, cv2.LINE_AA)
            cv2.rectangle(panel, (20, y_pos + 8), (390, y_pos + 22), (51, 65, 85), -1)
            color = (34, 197, 94) if rank == 0 else (59, 130, 246)
            cv2.rectangle(panel, (20, y_pos + 8), (20 + int(370 * p), y_pos + 22), color, -1)

        cv2.putText(panel, "[SPACE/N] Next Video   [Q] Quit", (20, 456), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)

        combined = np.hstack([vid, panel])
        cv2.imshow("AUTSL Sign Language Recognition - Live Test Demo", combined)
        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), 27):
            cap.release()
            return False
        if key in (ord(" "), ord("n")):
            cap.release()
            return True


def main():
    parser = argparse.ArgumentParser(description="Test R(2+1)D-18 on unseen AUTSL videos.")
    parser.add_argument("videos", nargs="*", help="Paths to .mp4 files (default: test_samples/*.mp4)")
    parser.add_argument("--gui", action="store_true", help="Open side-by-side presentation video player")
    args = parser.parse_args()

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    device = get_device()
    model = r2plus1d_18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, len(labels)))
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.to(device).eval()

    paths = args.videos if args.videos else sorted(glob.glob(os.path.join(PROJ, "test_samples", "*.mp4")))
    if not paths:
        print("No videos found. Pass a video path or place .mp4 files in test_samples/.")
        return

    print(f"Loaded R(2+1)D-18 on {device} | Testing {len(paths)} unseen video(s):\n")
    for p in paths:
        probs_single, probs_tta, latency_ms = infer_video(model, p, device)
        top3 = np.argsort(-probs_tta)[:3]
        s_idx = int(np.argmax(probs_single))
        print(f"Video: {os.path.basename(p)}  (Latency: {latency_ms:.1f} ms)")
        print(f"  No-TTA Top-1 : {labels[s_idx]['tr']} ({probs_single[s_idx]*100:.1f}%)")
        print("  With-TTA Top-3:")
        for rank, idx in enumerate(top3, 1):
            print(f"    {rank}. {labels[idx]['tr']:14s} ({labels[idx]['en']:10s}) — {probs_tta[idx]*100:.1f}%")
        print()
        if args.gui:
            keep_going = play_gui(p, probs_tta, latency_ms, labels)
            if not keep_going:
                break

    if args.gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
