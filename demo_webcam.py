"""
Real-time Turkish Sign Language (AUTSL, 20 signs) Webcam Demo.
Uses the fine-tuned R(2+1)D-18 model trained on Google Colab.

Usage:
    python3 demo_webcam.py
Controls:
    - Continuous sliding-window prediction (every 8 frames)
    - Press 'q' or ESC to quit
"""
import json
import os
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
WEIGHTS_PATH = os.path.join(RESULTS_DIR, "r2plus1d_18_best.pt")
LABELS_PATH = os.path.join(RESULTS_DIR, "labels.json")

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


def load_model(num_classes, device):
    model = r2plus1d_18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, num_classes))
    state = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def main():
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    device = get_device()
    print(f"Loading R(2+1)D-18 on {device} for {len(labels)} Turkish signs...")
    model = load_model(len(labels), device)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (camera index 0).")

    buffer = deque(maxlen=SEQ_LEN)
    top3 = []
    frame_idx = 0

    print("Webcam ready! Perform any of the 20 Turkish signs. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Center square crop to match AUTSL 512x512 aspect ratio
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = frame[y0 : y0 + side, x0 : x0 + side]
        resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        buffer.append(rgb)
        frame_idx += 1

        # Predict every 6 frames once buffer is full
        if len(buffer) == SEQ_LEN and frame_idx % 6 == 0:
            clip = np.stack(list(buffer), axis=0).astype(np.float32) / 255.0  # (T, H, W, C)
            clip = np.transpose(clip, (3, 0, 1, 2))  # (C, T, H, W)
            clip = (clip - K_MEAN) / K_STD
            tensor = torch.from_numpy(clip).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
            idxs = np.argsort(-probs)[:3]
            top3 = [(labels[i]["tr"], labels[i]["en"], float(probs[i])) for i in idxs]

        # Draw UI overlay
        cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), (59, 130, 246), 2)
        overlay = frame.copy()
        cv2.rectangle(overlay, (16, 16), (390, 170), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cv2.putText(frame, "TID Sign Language Recognition (R(2+1)D-18)", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1, cv2.LINE_AA)
        if top3:
            for rank, (tr, en, prob) in enumerate(top3):
                y_pos = 80 + rank * 30
                color = (34, 197, 94) if rank == 0 else (226, 232, 240)
                text = f"{rank+1}. {tr.upper()} ({en}) - {prob*100:.1f}%"
                cv2.putText(frame, text, (28, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.62 if rank == 0 else 0.52, color, 2 if rank == 0 else 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, f"Buffering frames: {len(buffer)}/{SEQ_LEN}...", (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (250, 204, 21), 2, cv2.LINE_AA)

        cv2.imshow("Turkish Sign Language Recognition - AUTSL", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
