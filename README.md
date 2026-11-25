# Derin Öğrenme Tabanlı Türk İşaret Dili Tanıma (AUTSL)

Gerçek dünya **AUTSL (Ankara University Turkish Sign Language)** veri setindeki 20 günlük Türkçe işaret üzerinde eğitilmiş ve karşılaştırılmış **3 Derin Sinir Ağı (Deep Neural Network)** mimarisi.

## Sonuçlar (Resmi Kişiden Bağımsız AUTSL Test Seti — 324 Video)

| Model (Derin Sinir Ağı) | Best Val Acc | Test Top-1 Acc | Test Top-5 Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **1. ResNet18 (Frozen) + BiLSTM (Attention)** | 24.18% | 12.96% | 42.90% | 10.63% |
| **2. ResNet18 (Frozen) + Temporal Transformer** | 20.91% | 8.95% | 35.49% | 6.43% |
| **3. R(2+1)D-18 (End-to-End 3D-CNN)** | **97.98%** | **94.75%** | **100.00%** | **94.75%** |

## Proje Dosyaları

- `AUTSL_Turkish_Sign_Language.ipynb` — Google Colab'da paylaşılabilir ve çalıştırılabilir tam notebook (çıktılar ve grafikler gömülü)
- `presentation.html` — Hocanın istediği 6 bölüme tam uyumlu 10 dakikalık Türkçe sunum (tarayıcıda açın, `←` / `→` ile ilerleyin, `Cmd+P` ile PDF alın)
- `run_pipeline.py` — Colab T4 GPU üzerinde tüm veri indirme, eğitim ve grafik üretimini yapan Python betiği
- `demo_webcam.py` — Eğitilen `R(2+1)D-18` modeli ile gerçek zamanlı webcam test uygulaması
- `results/` — Eğitilen model ağırlıkları (`r2plus1d_18_best.pt`), metrikler (`summary.json`, `labels.json`) ve 4 sunum grafiği (`*.png`)

## 1. Google Colab'da Paylaşma ve Test Etme (Takım Arkadaşları İçin)

1. [Google Colab](https://colab.research.google.com) adresini açın.
2. **File → Upload notebook** diyerek `AUTSL_Turkish_Sign_Language.ipynb` dosyasını yükleyin.
3. **File → Save a copy in Drive** tıklayın, ardından sağ üstten **Share** (Paylaş) → *"Bağlantıya sahip herkes görüntüleyebilir/düzenleyebilir"* seçip linki takım arkadaşlarınıza (Anas vb.) gönderin.
4. Takım arkadaşlarınız tüm sonuçları ve grafikleri doğrudan görebilir; yeniden eğitmek veya test etmek için **Runtime → Change runtime type → T4 GPU** seçip **Runtime → Run all** tıklamaları yeterlidir.

## 2. Bilgisayarda Canlı Webcam ile Test Etme

```bash
pip install -r requirements.txt
python3 demo_webcam.py
```

Kameranın karşısında aşağıdaki 20 Türkçe işaretten birini yapın (çıkmak için `q` tuşuna basın):
`selam`, `tesekkur`, `evet`, `hayir`, `tamam`, `ozur_dilemek`, `yardim`, `anne`, `baba`, `aile`, `arkadas`, `okul`, `ev`, `doktor`, `kitap`, `telefon`, `yemek`, `cay`, `sevmek`, `iyi`.

## 3. Kullanılan Sinir Ağı Yöntemi (Soru-Cevap Özeti)

- **Tüm modeller Yapay Sinir Ağıdır (PyTorch):**
  1. **ResNet18 + BiLSTM + Attention:** 2B evrişimli sinir ağı (CNN) + çift yönlü tekrarlayan sinir ağı (RNN/LSTM).
  2. **ResNet18 + Temporal Transformer:** 2B CNN + çok başlı öz-dikkat (Multi-Head Self-Attention) ağı.
  3. **R(2+1)D-18 (Kazanan Model):** Kinetics-400 üzerinde ön-eğitimli 3B uzamsal-zamansal evrişimli sinir ağı. Her 3B evrişimi `1×3×3` (uzamsal) + `3×1×1` (zamansal) olarak ayırarak hem el şeklini hem de zaman içindeki hareketi aynı anda öğrenir.
- **Neden R(2+1)D-18 çok daha yüksek çıktı?** Dondurulmuş 2B ImageNet özellikleri hareket yerine arka plan/kıyafet bilgisini kodladığı için yeni işaretçilerde genelleme yapamaz. Uçtan uca eğitilen 3B sinir ağı doğrudan hareketi öğrendiği için yeni kişilerde **%94.75 Top-1 / %100 Top-5** doğruluğa ulaşır.
