"""
Merges results/competitors_results.json (from train_fair_competitors.py on Colab)
into results/summary.json, regenerates results/model_comparison.png, and updates
presentation.html automatically (comparison table, embedded chart, and 3D Grad-CAM slide).

Usage:
    .venv/bin/python update_presentation.py
"""
import base64
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJ = os.path.dirname(os.path.abspath(__file__))
SUMMARY_PATH = os.path.join(PROJ, "results", "summary.json")
COMP_PATH = os.path.join(PROJ, "results", "competitors_results.json")
CHART_PATH = os.path.join(PROJ, "results", "model_comparison.png")
GRADCAM_PATH = os.path.join(PROJ, "results", "gradcam_examples.png")
PRES_PATH = os.path.join(PROJ, "presentation.html")


def b64_png(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def rebuild_comparison_chart(models, num_classes):
    sns.set_theme(style="whitegrid", font_scale=1.02)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    names = [m["name"] for m in models]
    top1s = [m["test_top1"] * 100 for m in models]
    top5s = [m["test_top5"] * 100 for m in models]
    f1s = [m["test_f1"] * 100 for m in models]

    x = np.arange(len(names))
    w = 0.25
    b1 = ax.bar(x - w, top1s, w, label="Test Top-1 Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x, top5s, w, label="Test Top-5 Accuracy (%)", color="#10b981")
    b3 = ax.bar(x + w, f1s, w, label="Macro F1-Score (%)", color="#f59e0b")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight="bold", fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"AUTSL ({num_classes} Turkish Signs) — Signer-Independent Test Comparison", fontweight="bold", pad=12)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=180)
    plt.close()
    print(f"Updated chart: {CHART_PATH}")


def build_table_rows(models):
    best_top1 = max(m["test_top1"] for m in models)
    rows = []
    for m in models:
        is_best = abs(m["test_top1"] - best_top1) < 1e-6
        cls = ' class="best-row"' if is_best else ""
        t_s = m.get("train_time_s", 0.0)
        t_str = f"{t_s/60:.1f} dk" if t_s >= 90 else f"{t_s:.0f} sn"
        rows.append(
            f"            <tr{cls}><td>{m['name']}</td>"
            f"<td>{m['best_val_acc']*100:.2f}%</td>"
            f"<td>{m['test_top1']*100:.2f}%</td>"
            f"<td>{m['test_top5']*100:.2f}%</td>"
            f"<td>{m['test_f1']*100:.2f}%</td>"
            f"<td>{t_str}</td></tr>"
        )
    return "\n".join(rows)


def main():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    models = list(summary["models"])

    if os.path.exists(COMP_PATH):
        with open(COMP_PATH, "r", encoding="utf-8") as f:
            comp = json.load(f)
        by_name = {m["name"]: m for m in models}
        for m in comp.get("models", []):
            by_name[m["name"]] = m
        # Sort by test_top1 ascending so progression reads cleanly from weakest -> strongest
        models = sorted(by_name.values(), key=lambda m: m["test_top1"])
        summary["models"] = models
        with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Merged {len(comp.get('models', []))} competitor models into {SUMMARY_PATH}")
    else:
        print(f"No {COMP_PATH} found yet — updating presentation.html with current {len(models)} models + Grad-CAM.")

    rebuild_comparison_chart(models, summary.get("num_classes", 226))

    with open(PRES_PATH, "r", encoding="utf-8") as f:
        html = f.read()

    # 1. Update Slide 7 comparison chart image
    new_chart_uri = b64_png(CHART_PATH)
    slide7_pattern = re.compile(
        r'(<!-- SLIDE 7: DENEYLER - MODEL KARŞILAŞTIRMASI -->.*?<div class="chart-wrap">\s*<img src=")data:image/png;base64,[^"]+(")',
        re.S,
    )
    html, n_img = slide7_pattern.subn(rf"\g<1>{new_chart_uri}\g<2>", html, count=1)

    # 2. Update Slide 7 comparison table
    table_pattern = re.compile(
        r'(<!-- SLIDE 7: DENEYLER - MODEL KARŞILAŞTIRMASI -->.*?<table>\s*<thead>\s*<tr>).*?(</tr>\s*</thead>\s*<tbody>).*?(</tbody>)',
        re.S,
    )
    new_headers = "<th>Model</th><th>Val</th><th>Test Top-1</th><th>Top-5</th><th>F1</th><th>Süre</th>"
    new_tbody = "\n" + build_table_rows(models) + "\n          "
    html, n_tbl = table_pattern.subn(rf"\g<1>{new_headers}\g<2>{new_tbody}\g<3>", html, count=1)

    # 3. Add or refresh Slide 9.5 (3D Grad-CAM Explainability) right before SLIDE 10
    if os.path.exists(GRADCAM_PATH):
        gradcam_uri = b64_png(GRADCAM_PATH)
        gradcam_slide = f"""  <!-- SLIDE GRADCAM: AÇIKLANABİLİRLİK -->
  <section class="slide">
    <div class="top-bar">
      <span class="badge">6. Deneyler – 3B Grad-CAM Açıklanabilirlik</span>
      <span class="time-pill">9:00 – 9:30</span>
    </div>
    <div class="content">
      <h2>Model Nereye Bakıyor? (Görülmemiş İşaretçi — Signer 27)</h2>
      <div class="chart-wrap" style="max-height:56vh;">
        <img src="{gradcam_uri}" alt="R(2+1)D-18 3D Grad-CAM" style="max-height:53vh;" />
      </div>
      <div class="card" style="padding:14px 20px; border-left:4px solid var(--green);">
        <p style="font-size:15.5px;"><strong>Görsel Kanıt:</strong> <code>layer4</code> üzerinde hesaplanan 3B uzamsal-zamansal Grad-CAM ısı haritaları, <strong>R(2+1)D-18</strong> ağının arka plan (duvar/dolap) yerine doğrudan <strong>el, kol ve yüz hareketlerine</strong> odaklandığını doğrular.</p>
      </div>
    </div>
    <div style="color:var(--muted); font-size:14px;">Üç görülmemiş test videosu (anne %91.9, baba %87.6, evet %90.2) — Arka plan tamamen mavi (sıfır dikkat).</div>
  </section>

"""
        if "<!-- SLIDE GRADCAM: AÇIKLANABİLİRLİK -->" in html:
            gc_pat = re.compile(r"  <!-- SLIDE GRADCAM: AÇIKLANABİLİRLİK -->.*?</section>\s*", re.S)
            html = gc_pat.sub(gradcam_slide, html, count=1)
        else:
            html = html.replace("  <!-- SLIDE 10:", gradcam_slide + "  <!-- SLIDE 10:", 1)

    with open(PRES_PATH, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Updated {PRES_PATH} (chart replaced: {n_img}, table replaced: {n_tbl}, Grad-CAM embedded: {os.path.exists(GRADCAM_PATH)})")


if __name__ == "__main__":
    main()
