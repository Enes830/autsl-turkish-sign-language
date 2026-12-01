# Derin Öğrenme Tabanlı Türk İşaret Dili Tanıma (AUTSL)

Gerçek dünya **AUTSL (Ankara University Turkish Sign Language)** veri setindeki 20 günlük Türkçe işaret üzerinde eğitilmiş ve karşılaştırılmış **Derin Sinir Ağı (Deep Neural Network)** mimarileri, **3B Grad-CAM** açıklanabilirlik analizi ve gerçek zamanlı sunum demosu.

## Sonuçlar (Resmi Kişiden Bağımsız AUTSL Test Seti — 324 Video, 6 Görülmemiş İşaretçi)

| Model (Derin Sinir Ağı) | Eğitim Süresi (T4 GPU) | Best Val Acc | Test Top-1 Acc | Test Top-5 Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. ResNet18 (Frozen) + BiLSTM (Attention)** | 28.8 sn (35 ep) | 24.18% | 12.96% | 42.90% | 10.63% |
| **2. ResNet18 (Frozen) + Temporal Transformer** | 28.2 sn (35 ep) | 20.91% | 8.95% | 35.49% | 6.43% |
| **3. R(2+1)D-18 (End-to-End 3D-CNN)** | **22.7 dk (12 ep)** | **97.98%** | **94.75%** | **100.00%** | **94.75%** |

> **Adil Karşılaştırma Güncellemesi:** `run_pipeline.py` dosyası ayrıca dondurulmuş 2B taban çizgisini **uçtan uca ince ayarlı `ResNet18 (layer3+4) + BiLSTM`**, **standart 3B-CNN (`R3D-18`)** ve **`R(2+1)D-18`** ile aynı veri artırma ve TTA koşullarında (No-TTA vs. With-TTA ablasyonu + parametre/gecikme ölçümleriyle) kıyaslayacak şekilde genişletilmiştir.

## Proje Dosyaları

- [`AUTSL_Turkish_Sign_Language.ipynb`](AUTSL_Turkish_Sign_Language.ipynb) — Google Colab'da paylaşılabilir ve çalıştırılabilir tam notebook (çıktılar ve grafikler gömülü)
- [`presentation.html`](presentation.html) — Hocanın istediği 6 bölüme tam uyumlu 10 dakikalık Türkçe sunum (`←` / `→` ile ilerleyin, `Cmd+P` ile PDF alın)
- [`run_pipeline.py`](run_pipeline.py) — Colab T4 GPU üzerinde veri indirme, 4-modelli adil eğitim kıyaslaması ve grafik üretimini yapan Python betiği
- [`gradcam_visualize.py`](gradcam_visualize.py) — Eğitilen `R(2+1)D-18` modelinin görülmemiş test videolarında el/kol hareketine odaklandığını gösteren **3B Grad-CAM** görselleştirme betiği (`results/gradcam_examples.png`)
- [`test_video.py`](test_video.py) — Görülmemiş `.mp4` test videoları üzerinde CLI veya yan yana sunum arayüzlü (`--gui`) canlı test aracı
- [`demo_webcam.py`](demo_webcam.py) — `SPACE` ile 2 sn kayıt (Trigger Mode), sürekli mod (`M`), güven eşiği (`%60`), Top-3 olasılık çubukları ve Türkçe cümle oluşturuculu canlı webcam uygulaması
- [`INSTRUCTOR_QA.md`](INSTRUCTOR_QA.md) — Hoca soruları (veri seti boyutu, eğitim süreleri, overfitting, Label Smoothing 0.619 matematiksel tabanı, hata analizi vb.) ve teknik cevap rehberi
- [`DEMO_GUIDE.md`](DEMO_GUIDE.md) — Sunumda risksiz ve etkileyici 3 katmanlı demo uygulama rehberi
- `results/` — Eğitilen model ağırlıkları (`r2plus1d_18_best.pt`), metrikler (`summary.json`, `labels.json`) ve sunum grafikleri (`*.png`)

## 1. Hızlı Kurulum ve Canlı Demo

```bash
# 1. Görülmemiş AUTSL test videolarını yan yana sunum penceresinde test et (Önerilen)
.venv/bin/python test_video.py --gui

# 2. 3B Grad-CAM görselleştirmesini üret
.venv/bin/python gradcam_visualize.py

# 3. Canlı webcam demosunu başlat (SPACE: 2 sn işaret kaydet, M: mod değiştir, C: temizle, S: seslendir, Q: çık)
.venv/bin/python demo_webcam.py
```

20 Türkçe işaret sınıfı:
`selam`, `tesekkur`, `evet`, `hayir`, `tamam`, `ozur_dilemek`, `yardim`, `anne`, `baba`, `aile`, `arkadas`, `okul`, `ev`, `doktor`, `kitap`, `telefon`, `yemek`, `cay`, `sevmek`, `iyi`.

## 2. Google Colab'da Yeniden Eğitim

1. [Google Colab](https://colab.research.google.com) üzerinde `Runtime → Change runtime type → T4 GPU` seçin.
2. `AUTSL_Turkish_Sign_Language.ipynb` veya `run_pipeline.py` dosyasını çalıştırarak tüm deneyleri ve grafikleri yeniden üretebilirsiniz.
