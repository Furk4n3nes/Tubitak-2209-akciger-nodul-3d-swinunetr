# LUNA16 Veri Seti Üzerinde 3B SwinUNETR ile Akciğer Nodülü Segmentasyonu

**TÜBİTAK 2209-A — Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı** kapsamında geliştirilen bu proje, düşük dozlu 3B göğüs bilgisayarlı tomografi (BT) taramalarında akciğer nodüllerinin otomatik tespiti ve hacimsel segmentasyonu için sıfırdan eğitilmiş bir **3B SwinUNETR** derin öğrenme boru hattı sunar.

---

## İçindekiler

- [Proje Özeti](#proje-özeti)
- [Veri Seti ve Ön İşleme](#veri-seti-ve-ön-i̇şleme)
- [Model Mimarisi ve Eğitim](#model-mimarisi-ve-eğitim)
- [Doğrulama Performansı (`subset4`)](#doğrulama-performansı-subset4)
- [Görsel Sonuçlar](#görsel-sonuçlar)
- [Eğitilmiş Model Ağırlıkları](#eğitilmiş-model-ağırlıkları)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum ve Kullanım](#kurulum-ve-kullanım)

---

## Proje Özeti

Akciğer kanserinin erken teşhisinde BT görüntülerindeki nodüllerin doğru lokalizasyonu ve 3B hacimsel sınırlandırılması kritik öneme sahiptir. Bu çalışmada, **MONAI** kütüphanesi üzerindeki hiyerarşik **3B SwinUNETR** (Swin Transformers for Semantic Segmentation of Brain Tumors / Medical Images) mimarisi, **LUNA16** veri seti üzerinde sıfırdan eğitilmiştir. Sistem; izotropik yeniden örnekleme, Hounsfield Unit (HU) pencereleme, 3B yama tabanlı eğitim, çoklu eşik taraması, bağlı bileşen gürültü temizleme ve tam boy göğüs BT taramaları üzerinde **Gaussian ağırlıklı 3B Sliding Window Inference** aşamalarını uçtan uca kapsamaktadır.

---

## Veri Seti ve Ön İşleme

Çalışmada **LUNA16 (LUng Nodule Analysis 2016)** veri setinin `subset0–subset4` alt kümeleri kullanılmıştır:

| Bölüm | Alt Kümeler | Yama Sayısı | Dağılım |
| :--- | :--- | :---: | :--- |
| **Eğitim Seti** | `subset0` – `subset3` | **974 yama** | Pozitif (nodüllü) + Negatif (temiz akciğer) |
| **Bağımsız Doğrulama Seti** | `subset4` | **256 yama** | **141 pozitif** (nodüllü) + **115 negatif** (temiz) |

**Ön İşleme Boru Hattı (`src/preprocess.py`):**
1. **İzotropik Yeniden Örnekleme:** Tüm `.mhd/.raw` BT hacimleri SimpleITK ile `1.0 × 1.0 × 1.0 mm` izotropik voksel aralığına yeniden örneklenir (görüntülerde doğrusal, maskelerde en yakın komşu interpolasyonu).
2. **HU Pencereleme ve Normalizasyon:** Akciğer parankimini ve nodül kontrastını belirginleştirmek için yoğunluk değerleri `[-1000, 400]` HU aralığına kırpılır ve `[0, 1]` aralığına doğrusal olarak ölçeklenir.
3. **3B Yama (Patch) Üretimi:** Her nodül merkezinden ±12 mm rastgele kaydırma ile `96 × 96 × 96` boyutunda pozitif yamalar; akciğer maskesi içinde ve tüm nodüllere en az 48 mm uzaklıkta olacak şekilde negatif yamalar üretilir.
4. **3B Veri Artırma (`src/dataset.py`):** Eğitim sırasında her üç eksende (`Z, Y, X`) rastgele yansıtma (flip) ve aksiyel düzlemde 90° katlarında rastgele döndürme (`rot90`) uygulanır.

---

## Model Mimarisi ve Eğitim

- **Mimari:** 3B `SwinUNETR` (`in_channels=1`, `out_channels=1`, `feature_size=48`, `spatial_dims=3`, sıfırdan eğitim)
- **Kayıp Fonksiyonu:** `DiceFocalLoss` (`sigmoid=True`, `squared_pred=True`, `lambda_dice=1.0`, `lambda_focal=1.0`)
- **Optimizasyon:** `AdamW` (`lr=1e-4`, `weight_decay=1e-5`) + `CosineAnnealingLR` (`eta_min=1e-6`)
- **Eğitim Süresi ve Hızlandırma:** 40 Epoch, `batch_size=4`, FP16 Automatic Mixed Precision (`torch.amp`) ve gradient checkpointing
- **En İyi Doğrulama Hacimsel Dice Skoru:** **`0.6709` (Epoch 32)**

---

## Doğrulama Performansı (`subset4`)

Eğitimde hiç görülmemiş `subset4` doğrulama seti (256 yama: 141 nodüllü pozitif, 115 temiz negatif) üzerinde **Eşik = `0.70`** ve **Min. 15 Voksel Bağlı Bileşen Filtresi** ile elde edilen performans metrikleri:

| Metrik | Değer | Detay |
| :--- | :---: | :--- |
| **Doğruluk (Accuracy)** | **%86.33** | 221 / 256 yama |
| **Duyarlılık (Sensitivity / Recall)** | **%92.20** | 130 / 141 nodül yakalandı |
| **Özgüllük (Specificity)** | **%79.13** | 91 / 115 temiz yama doğru elendi |
| **Kesinlik (Precision)** | **%84.42** | Tespit bazlı |
| **F1-Skoru (Tespit Bazlı)** | **%88.14** | Duyarlılık ve kesinlik harmonik ortalaması |
| **Global Voksel Dice Skoru** | **0.6429** | Tüm doğrulama vokselleri üzerinden |

### Eşik (Threshold) Taraması Özeti

`0.3` ile `0.7` aralığında yapılan olasılık eşiği taramasında modelin nodül yakalama oranının **%95+ seviyesinde kararlı** kaldığı gözlemlenmiştir. Düşük eşiklerde artan küçük yanlış pozitif adacıkları, **0.70 olasılık eşiği + minimum 15 voksel bağlı bileşen filtresi** ile temizlenerek duyarlılık (%92.20) ve özgüllük (%79.13) arasında en dengeli klinik çalışma noktası elde edilmiştir.

---

## Görsel Sonuçlar

### 1. Eğitim ve Doğrulama Eğrileri

![Eğitim ve Doğrulama Eğrileri](results/training_curves.png)

*40 epoch boyunca `DiceFocalLoss` eğitim/doğrulama kayıpları ve `subset4` pozitif doğrulama hacimsel Dice skoru. Model aşırı öğrenme göstermeden kararlı biçimde yakınsamış ve **Epoch 32'de 0.6709** ile en yüksek doğrulama Dice skoruna ulaşmıştır.*

### 2. Yama Bazlı Tahminler (`subset4`)

![Subset4 Yama Bazlı Tahminler](results/subset4_predictions.png)

*`subset4` doğrulama yamaları üzerinde ham BT kesiti, gerçek 3B küresel maske (yeşil) ve 3B SwinUNETR tahmini (kırmızı) karşılaştırması.*

![Subset4 Konturlu ve Yüksek Kontrastlı Tahminler](results/subset4_predictions_vivid.png)

*Yüksek kontrastlı dolgu ve kontur (yeşil: gerçek sınır, kırmızı kesikli: model tahmini) görselleştirmesi. Farklı boyut ve konumlardaki nodüllerin merkez ve sınır örtüşmesinin yüksek olduğu görülmektedir.*

### 3. Tam Boy Göğüs BT Sliding Window Çıkarımları

![Tipik Nodüllerde Tam Boy BT Çıkarımı](results/full_ct_typical_nodules.png)

*Eğitimde görülmemiş tam boy 3B göğüs BT taramalarında (`overlap=0.5`, Gaussian ağırlıklı kayan pencere + akciğer maskeleme + 15 voksel filtresi) tipik **17.5–17.8 mm** nodüllerde **0.83–0.87 lokal 3B Dice** skoru ve **sıfır yanlış pozitif** başarısı elde edilmiştir.*

![Büyük Plevral Kitlede Tam Boy BT Çıkarımı](results/full_ct_19247886.png)

*Aykırı ölçekteki **32.3 mm** plevral kitle vakasında model kitlenin anatomik konumunu doğru biçimde yakalamış; ancak eğitim dağılımındaki tipik nodül çaplarıyla oluşan ölçek farkı ve göğüs duvarına komşuluk nedeniyle hacimsel sınır kapsaması sınırlı kalmıştır.*

### 4. Karmaşıklık Matrisi Analizi (`subset4`)

![Subset4 Yama ve Voksel Bazlı Karmaşıklık Matrisi](results/confusion_matrix_subset4.png)

*Sol: 256 doğrulama yaması üzerinde tespit bazlı karmaşıklık matrisi (TP=130, FN=11, TN=91, FP=24; Eşik=0.70, Min. 15 Voksel). Sağ: Global voksel bazlı karmaşıklık matrisi (Global Dice=0.643).*

---

## Eğitilmiş Model Ağırlıkları

Eğitilmiş 3B SwinUNETR ağırlık dosyası (`best_swinunetr.pth`, ~248 MB) GitHub'ın 100 MB dosya boyutu sınırı nedeniyle depo içine dahil edilmemiş, **GitHub Releases (`v1.0.0`)** üzerinden paylaşılmıştır:

- [best_swinunetr.pth İndir (Releases)](../../releases)

İndirilen dosyayı `checkpoints/best_swinunetr.pth` konumuna yerleştirerek doğrulama ve çıkarım betiklerini doğrudan çalıştırabilirsiniz.

---

## Proje Yapısı

```text
.
├── notebooks/
│   └── tomografi.ipynb               # Uçtan uca Google Colab eğitim ve analiz defteri
├── results/
│   ├── training_curves.png           # Eğitim/doğrulama kayıp ve Dice eğrileri
│   ├── subset4_predictions.png       # Yama bazlı tahmin karşılaştırması
│   ├── subset4_predictions_vivid.png # Yüksek kontrastlı konturlu tahminler
│   ├── full_ct_typical_nodules.png   # Tipik nodüllerde tam boy BT çıkarımı
│   ├── full_ct_19247886.png          # Büyük plevral kitlede tam boy BT çıkarımı
│   └── confusion_matrix_subset4.png  # Yama ve voksel bazlı karmaşıklık matrisi
├── src/
│   ├── preprocess.py                 # 1x1x1 mm resampling, HU pencereleme, 96³ yama üretimi
│   ├── dataset.py                    # PyTorch Dataset ve 3B flip/rotasyon veri artırma
│   ├── train.py                      # 3B SwinUNETR, DiceFocalLoss, AMP eğitim döngüsü
│   ├── evaluate.py                   # Eşik taraması, karmaşıklık matrisi ve grafikler
│   └── inference.py                  # Tam boy BT Sliding Window Inference ve maskeleme
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Kurulum ve Kullanım

### 1. Bağımlılıkların Kurulumu

```bash
pip install -r requirements.txt
```

### 2. Ön İşleme ve 3B Yama Üretimi

LUNA16 veri seti dizinini vererek `96 × 96 × 96` boyutunda eğitim (`subset0-3`) ve doğrulama (`subset4`) yamalarını üretin:

```bash
python src/preprocess.py \
  --data_dir /path/to/luna16 \
  --output_dir data/patches \
  --val_subset subset4
```

### 3. Model Eğitimi

```bash
python src/train.py \
  --patch_dir data/patches \
  --ckpt_dir checkpoints \
  --epochs 40 \
  --batch_size 4 \
  --lr 1e-4
```

### 4. Doğrulama, Eşik Taraması ve Karmaşıklık Matrisi

```bash
python src/evaluate.py \
  --val_dir data/patches/val \
  --ckpt_path checkpoints/best_swinunetr.pth \
  --history_path checkpoints/history.json \
  --output_dir results \
  --threshold 0.70 \
  --min_voxels 15
```

### 5. Tam Boy 3B Göğüs BT Çıkarımı (Sliding Window Inference)

```bash
python src/inference.py \
  --mhd_path /path/to/luna16/subset4/<seriesuid>.mhd \
  --lung_mask_path /path/to/luna16/seg-lungs-LUNA16/<seriesuid>.mhd \
  --annotations_csv /path/to/luna16/annotations.csv \
  --ckpt_path checkpoints/best_swinunetr.pth \
  --output_path results/full_ct_prediction.png \
  --threshold 0.50 \
  --overlap 0.5
```
