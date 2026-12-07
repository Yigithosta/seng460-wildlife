# SENG 460 – Wildlife Camera-Trap Classification

Çankaya Üniversitesi SENG 460 (Introduction to Deep Learning) bonus projesi. 6 sınıflı kamera tuzağı görüntü sınıflandırması (Kaggle, private community competition).

**Sınıflar:** `empty`, `gazellegrants`, `gazellethomsons`, `hartebeest`, `impala`, `wildebeest`
**Metrik:** macro F1

## Yaklaşım
- ImageNet ile önceden eğitilmiş **ConvNeXt-Tiny** (torchvision), son katman 6 sınıfa göre değiştirildi
- 288px girdi, augmentation: RandomResizedCrop, yatay çevirme, ColorJitter, RandomGrayscale (gece/IR kareleri), RandomErasing
- AdamW + OneCycle LR, label smoothing 0.1, mixed precision, 12 epoch
- %15 stratified doğrulama; en iyi macro F1'deki ağırlıklar saklanır
- Test tahmininde yatay çevirme TTA

## Notebook'lar
- `seng460_wildlife.ipynb` — v1: ConvNeXt-Tiny (ImageNet-1k), 288px, rastgele %15 doğrulama.
- `seng460_wildlife_v2.ipynb` — v2: sahne grubu bazlı doğrulama (≈ görülmemiş kameralar), ConvNeXt-Tiny ImageNet-22k (timm), doğal 288×384 çözünürlük, Mixup/CutMix + TrivialAugment, drop path, katman bazlı LR, EMA, isteğe bağlı 5-fold ensemble. `tools/make_v2.py` ile üretilir.
- `seng460_wildlife_v3.ipynb` — v3: ConvNeXt-Base CLIP (LAION-2B) ön eğitimi, 384×512, iki GPU, 5-fold (v2 ile aynı fold'lar), test dağılımına (sınıf başına 300) göre dengeli atama, test üzerinde otomatik self-training. v2: doğrulama 0.877, Kaggle public 0.825. `tools/make_v3.py` ile üretilir.

## Çalıştırma (Kaggle)
1. Notebook'u yarışmanın Code sekmesinde içe aktarın.
2. `train.csv` dosyasını (ders sayfasından) dataset olarak ekleyin; notebook `/kaggle/input` altında kendisi bulur.
3. Accelerator: GPU T4 x2, Internet: On → Run All.
4. Çıktı: `/kaggle/working/submission.csv`

## Veri
Veri bu repoda **yoktur**; yarışma kuralları gereği yeniden dağıtılamaz. Kaynak: Snapshot Serengeti (LILA BC, CDLA-Permissive-1.0).

> Swanson AB, Kosmala M, Lintott CJ, Simpson RJ, Smith A, Packer C (2015). Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna. *Scientific Data* 2: 150026.
