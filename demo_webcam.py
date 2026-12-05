"""
Real-time Turkish Sign Language (AUTSL, 20 or 226 signs) Presentation Webcam Demo.
Uses the fine-tuned R(2+1)D-18 model with two presentation-ready modes:

  1. TRIGGER Mode (Default — Recommended for Presentations):
     Press SPACE -> 1.5s countdown (hands off keyboard!) -> records a 2.0-second clip
     -> uniformly samples 16 frames (matching AUTSL training exactly!) -> Horizontal Flip TTA.
  2. CONTINUOUS Mode (Press 'm' to toggle):
     Frame-strided sliding window (stride=3 -> ~1.6s window at 30 FPS) with
     temporal probability smoothing.

Features:
  - 1.5s pre-record countdown so pressing SPACE is never recorded as part of the sign
  - AUTSL framing silhouette guide (press 'g' to toggle) to match training distance
  - Auto-adjusted confidence threshold (35% for 226 signs, 60% for 20 signs)
  - Top-5 animated probability bars + inference latency (ms)
  - Live Turkish Sentence Builder bar ('c' to clear, 's' to speak on macOS)

Usage:
    .venv/bin/python demo_webcam.py
"""
import json
import os
import platform
import subprocess
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
WEIGHTS_PATH = os.path.join(RESULTS_DIR, "r2plus1d_18_best.pt")
LABELS_PATH = os.path.join(RESULTS_DIR, "labels.json")

SEQ_LEN = 16
IMG_SIZE = 112
COUNTDOWN_SECONDS = 1.5  # [UPDATED] Hands-off-keyboard delay before recording starts
RECORD_SECONDS = 2.0
CONTINUOUS_STRIDE = 3  # 16 sampled frames * 3 / 30fps ~= 1.6s window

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
    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def predict_clip(model, frames_16, device, use_tta=True):
    t0 = time.perf_counter()
    clip = np.stack(frames_16, axis=0).astype(np.float32) / 255.0  # (T, H, W, C)
    clip = np.transpose(clip, (3, 0, 1, 2))  # (C, T, H, W)
    clip = (clip - K_MEAN) / K_STD
    tensor = torch.from_numpy(clip).unsqueeze(0).to(device)
    with torch.no_grad():
        if use_tta:
            logits = 0.5 * (model(tensor) + model(torch.flip(tensor, dims=[4])))
        else:
            logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return probs, latency_ms


def sample_uniform_frames(frame_list, target_len=SEQ_LEN):
    n = len(frame_list)
    if n == 0:
        return [np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)] * target_len
    idxs = np.linspace(0, n - 1, target_len, dtype=int)
    return [frame_list[i] for i in idxs]


def speak_turkish(text):
    if not text.strip():
        return
    if platform.system() == "Darwin":
        subprocess.Popen(["say", "-v", "Yelda", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def draw_hud(
    frame,
    x0,
    y0,
    side,
    num_classes,
    conf_threshold,
    mode,
    countdown_left,
    recording,
    rec_progress,
    top5,
    latency_ms,
    sentence,
    status_msg,
    show_guide=True,
):
    h, w = frame.shape[:2]

    # Center square crop guide (matches AUTSL 512x512 framing)
    if countdown_left > 0:
        box_color = (250, 204, 21)  # Yellow = get ready
    elif recording:
        box_color = (34, 197, 94)   # Green = recording sign
    else:
        box_color = (59, 130, 246)  # Blue = idle
    cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), box_color, 3 if (recording or countdown_left > 0) else 2)

    # [UPDATED] Subtle AUTSL body-framing silhouette (head + shoulders + lap level)
    if show_guide:
        guide_overlay = frame.copy()
        cx = x0 + side // 2
        head_y = y0 + int(side * 0.44)
        head_r = int(side * 0.085)
        cv2.circle(guide_overlay, (cx, head_y), head_r, (148, 163, 184), 2, cv2.LINE_AA)
        cv2.ellipse(
            guide_overlay,
            (cx, y0 + int(side * 0.86)),
            (int(side * 0.22), int(side * 0.30)),
            0,
            180,
            360,
            (148, 163, 184),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            guide_overlay,
            "Fit head & upper body (~1.5m back)",
            (x0 + 12, y0 + side - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.addWeighted(guide_overlay, 0.55, frame, 0.45, 0, frame)

    # Big center countdown banner so you can move hands off keyboard before recording
    if countdown_left > 0:
        cd_txt = f"GET READY... {countdown_left:.1f}s"
        cv2.putText(
            frame,
            cd_txt,
            (x0 + side // 2 - 145, y0 + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (250, 204, 21),
            3,
            cv2.LINE_AA,
        )
    elif recording:
        cv2.putText(
            frame,
            "SIGN NOW!",
            (x0 + side // 2 - 90, y0 + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (34, 197, 94),
            3,
            cv2.LINE_AA,
        )

    # Top-left prediction card (expanded cleanly for Top-5)
    overlay = frame.copy()
    cv2.rectangle(overlay, (16, 16), (450, 290), (15, 23, 42), -1)
    cv2.rectangle(overlay, (16, h - 78), (w - 16, h - 14), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    header = f"TID R(2+1)D-18 ({num_classes} signs) | Mode: {mode}"
    cv2.putText(frame, header, (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (148, 163, 184), 1, cv2.LINE_AA)

    if countdown_left > 0:
        cv2.putText(frame, f"HANDS DOWN... ({countdown_left:.1f}s)", (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (250, 204, 21), 2, cv2.LINE_AA)
    elif recording:
        cv2.putText(frame, "RECORDING SIGN (2.0s)...", (28, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (34, 197, 94), 2, cv2.LINE_AA)
        bar_w = int(400 * np.clip(rec_progress, 0.0, 1.0))
        cv2.rectangle(frame, (28, 88), (428, 106), (51, 65, 85), -1)
        cv2.rectangle(frame, (28, 88), (28 + bar_w, 106), (34, 197, 94), -1)
    elif top5:
        best_tr, best_en, best_p = top5[0]
        if best_p < conf_threshold:
            cv2.putText(
                frame,
                f"Belirsiz / Low conf (<{int(conf_threshold*100)}%)",
                (28, 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (250, 204, 21),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(frame, f"DETECTED: {best_tr.upper()} ({best_en})", (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (34, 197, 94), 2, cv2.LINE_AA)

        for rank, (tr, en, prob) in enumerate(top5):
            y_bar = 104 + rank * 32
            label_txt = f"{rank+1}. {tr} ({en}) {prob*100:.1f}%"
            cv2.putText(frame, label_txt, (28, y_bar), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (28, y_bar + 5), (428, y_bar + 15), (51, 65, 85), -1)
            fill_color = (34, 197, 94) if (rank == 0 and prob >= conf_threshold) else (59, 130, 246)
            cv2.rectangle(frame, (28, y_bar + 5), (28 + int(400 * prob), y_bar + 15), fill_color, -1)

        cv2.putText(frame, f"Latency (TTA): {latency_ms:.0f} ms | Thresh: {int(conf_threshold*100)}%", (28, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (148, 163, 184), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, status_msg, (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (250, 204, 21), 1, cv2.LINE_AA)

    # Bottom Sentence Builder + Controls bar
    sent_text = " ".join(sentence[-8:]) if sentence else "(Press SPACE -> 1.5s ready -> sign!)"
    cv2.putText(frame, f"Sentence: {sent_text}", (28, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (248, 250, 252), 2, cv2.LINE_AA)
    controls = "[SPACE] 1.5s Ready + Record  |  [G] Guide  |  [M] Mode  |  [C] Clear  |  [S] Speak  |  [Q] Quit"
    cv2.putText(frame, controls, (28, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)


def main():
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    num_classes = len(labels)
    # [UPDATED] Smart confidence threshold: 226 classes spread probability thinner than 20 classes
    conf_threshold = 0.35 if num_classes > 30 else 0.60
    cont_threshold = 0.55 if num_classes > 30 else 0.78

    device = get_device()
    print(f"Loading R(2+1)D-18 on {device} for {num_classes} Turkish signs (conf_threshold={conf_threshold:.2f})...")
    model = load_model(num_classes, device)

    # Warmup inference so first live prediction has low latency
    dummy = [np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)] * SEQ_LEN
    _, warm_ms = predict_clip(model, dummy, device, use_tta=True)
    print(f"Model ready (warmup: {warm_ms:.0f} ms). Default mode: TRIGGER (SPACE -> {COUNTDOWN_SECONDS}s countdown -> {RECORD_SECONDS}s record).")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (camera index 0).")

    mode = "TRIGGER"  # "TRIGGER" or "CONTINUOUS"
    countdown_end = 0.0
    recording = False
    rec_start = 0.0
    rec_frames = []
    show_guide = True

    cont_buffer = deque(maxlen=SEQ_LEN)
    ema_probs = None
    frame_idx = 0

    top5 = []
    latency_ms = 0.0
    sentence = []
    status_msg = "Sit ~1.5m back in guide & press SPACE"

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Center square crop to match AUTSL aspect ratio
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = frame[y0 : y0 + side, x0 : x0 + side]
        resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        frame_idx += 1

        now = time.perf_counter()
        countdown_left = max(0.0, countdown_end - now) if countdown_end > 0 else 0.0
        rec_progress = 0.0

        if mode == "TRIGGER":
            if countdown_end > 0 and now >= countdown_end:
                countdown_end = 0.0
                recording = True
                rec_start = now
                rec_frames = []
            if recording:
                rec_frames.append(rgb)
                elapsed = now - rec_start
                rec_progress = elapsed / RECORD_SECONDS
                if elapsed >= RECORD_SECONDS:
                    recording = False
                    sampled = sample_uniform_frames(rec_frames, SEQ_LEN)
                    probs, latency_ms = predict_clip(model, sampled, device, use_tta=True)
                    idxs = np.argsort(-probs)[:5]
                    top5 = [(labels[i]["tr"], labels[i]["en"], float(probs[i])) for i in idxs]
                    if top5[0][2] >= conf_threshold:
                        sentence.append(top5[0][0].upper())
                    rec_frames = []
        else:
            # CONTINUOUS mode with temporal stride so window matches ~1.6s sign duration
            if frame_idx % CONTINUOUS_STRIDE == 0:
                cont_buffer.append(rgb)
                if len(cont_buffer) == SEQ_LEN and (frame_idx // CONTINUOUS_STRIDE) % 4 == 0:
                    probs, latency_ms = predict_clip(model, list(cont_buffer), device, use_tta=True)
                    ema_probs = probs if ema_probs is None else (0.65 * probs + 0.35 * ema_probs)
                    idxs = np.argsort(-ema_probs)[:5]
                    top5 = [(labels[i]["tr"], labels[i]["en"], float(ema_probs[i])) for i in idxs]
                    if top5[0][2] >= cont_threshold and (not sentence or sentence[-1] != top5[0][0].upper()):
                        sentence.append(top5[0][0].upper())

        draw_hud(
            frame,
            x0,
            y0,
            side,
            num_classes,
            conf_threshold,
            mode,
            countdown_left,
            recording,
            rec_progress,
            top5,
            latency_ms,
            sentence,
            status_msg,
            show_guide=show_guide,
        )
        cv2.imshow("Turkish Sign Language Recognition - AUTSL", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" ") and mode == "TRIGGER" and not recording and countdown_end == 0.0:
            countdown_end = time.perf_counter() + COUNTDOWN_SECONDS
        elif key == ord("g"):
            show_guide = not show_guide
        elif key == ord("m"):
            mode = "CONTINUOUS" if mode == "TRIGGER" else "TRIGGER"
            countdown_end = 0.0
            recording = False
            rec_frames = []
            cont_buffer.clear()
            ema_probs = None
            status_msg = "Continuous mode: perform signs smoothly" if mode == "CONTINUOUS" else "Sit ~1.5m back in guide & press SPACE"
        elif key == ord("c"):
            sentence = []
        elif key == ord("s"):
            speak_turkish(" ".join(sentence))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
