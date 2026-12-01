# Presentation Demo Playbook — AUTSL Turkish Sign Language Recognition

Never rely solely on a live webcam in an unfamiliar classroom with unpredictable lighting. Follow this **3-Layer Demo Plan** so your presentation is guaranteed to look smooth, authentic, and technically impressive.

---

## Pre-Presentation Setup Checklist (5 Minutes Before Presenting)

Run these commands from the project folder to verify your environment before walking up:

```bash
cd /Users/enes/Documents/University/yapay_sinir_project

# 1. Verify unseen test videos run fast on Apple Silicon MPS / CPU
.venv/bin/python test_video.py

# 2. (Optional) Regenerate 3D Grad-CAM explainability figure
.venv/bin/python gradcam_visualize.py
```

- Close heavy apps so inference stays fast (~30–80 ms per clip on Apple Silicon MPS).
- Keep **two terminal tabs ready**:
  - **Tab 1:** Interactive Unseen Video Demo (`test_video.py --gui`)
  - **Tab 2:** Live Webcam Demo (`demo_webcam.py`)
- Have `results/gradcam_examples.png` open in Preview / browser to show **where** the 3D-CNN looks (hands/arms/face, not background).

---

## Layer 1 (Primary Demo — 60 sec, 100% Reliable): Interactive Unseen Test Videos

Launch the side-by-side presentation player on the unseen **Signer 27** AUTSL test videos:

```bash
.venv/bin/python test_video.py --gui
```

**What to say while it runs:**
1. *"These `.mp4` videos are from Signer 27 in the official AUTSL test split — our model never saw this person during training or validation."*
2. Point to the live panel on the right:
   - Predicted Turkish & English sign
   - Top-3 class probability bars
   - Real-time inference latency (ms) with Horizontal Flip TTA
3. Press **`SPACE`** or **`N`** to advance through `anne`, `baba`, and `evet`.
4. **Pro move:** Show `results/gradcam_examples.png` right after and say: *"Using 3D Grad-CAM on layer4, we verified that R(2+1)D-18 attends directly to the signer's hands and motion trajectory rather than the background."*

---

## Layer 2 (Live "Wow" Demo — 45 sec): Trigger-Based Webcam + Sentence Builder

Launch the upgraded webcam demo:

```bash
.venv/bin/python demo_webcam.py
```

### Why Trigger Mode (`SPACE`) Is Much Better Than Continuous Sliding Window
- AUTSL signs last **1.5–3 seconds** and are uniformly sampled into **16 frames**.
- A naive continuous 16-frame buffer at 30 FPS only captures **0.5 seconds** (too fast) and hallucinates signs while you sit idle.
- Our default **TRIGGER Mode** records a **2.0-second clip** when you press `SPACE`, uniformly samples 16 frames (matching training 100%), applies **Horizontal Flip TTA**, and rejects low-confidence idle frames (`< 60%`).

### Controls During the Demo
| Key | Action |
| :--- | :--- |
| **`SPACE`** | Record a 2.0-second sign clip → predict Top-3 & append to Sentence bar |
| **`M`** | Toggle between `TRIGGER` mode (recommended) and `CONTINUOUS` mode (stride=3) |
| **`C`** | Clear the built sentence |
| **`S`** | Speak the recognized Turkish sentence aloud (macOS `say -v Yelda`) |
| **`Q` / `ESC`** | Quit cleanly |

### Best Signs to Perform Live (100% Test F1 & Visually Distinct)
Practice **3–4** of these before class:
1. **`selam`** (wave / greeting) — 100% F1
2. **`telefon`** (phone handshape near ear) — 100% F1
3. **`evet`** (nod / affirmative sign) — 100% F1
4. **`hayir`** (negative sign) — 100% F1
5. **`anne`** (mother) — 100% F1

### Classroom Framing Tips
- Stand/sit so your **head, shoulders, and chest** fill the **blue center square** (matching AUTSL 512×512 framing).
- Avoid busy moving people directly behind you.
- Press `SPACE`, perform the sign smoothly over ~1.5–2 seconds, and hold briefly until the green progress bar completes.
- Chain 2 signs (e.g., `SELAM` → `ANNE`) to show the **Sentence Builder** at the bottom, then press **`S`** to let macOS speak it in Turkish!

---

## Layer 3 (Backup Safety Net — Always Prepare This)

Before the presentation day, record a **30-second screen recording** (`Cmd + Shift + 5` on macOS) of yourself running `demo_webcam.py` at home in good lighting. Keep that `.mov`/`.mp4` file in a browser tab or Desktop folder. If the classroom projector, lighting, or camera fails, play the recording calmly — you still demonstrate real working inference without losing momentum.
