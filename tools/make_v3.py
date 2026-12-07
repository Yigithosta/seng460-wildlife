"""Generates seng460_wildlife_v3.ipynb. Run: .venv/bin/python tools/make_v3.py"""
import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# SENG 460 – Wildlife Camera-Trap Classification · v3

v2 (ConvNeXt-Tiny, 288×384, 5-fold) doğrulama macro F1 **0.877**; en zayıf sınıf Grant ceylanı (F1 0.75, recall 0.69).
v3'teki değişiklikler, ceylanları ayıran küçük detayları (arka/kuyruk üstü beyaz bölge, yan şerit, boynuz) yakalamak için:

- **ConvNeXt-Small** (ImageNet-22k): Tiny'nin yaklaşık 2 katı kapasite
- **384×512** çözünürlük (görüntüler 1.33× büyütülür): uzaktaki hayvanlarda daha fazla piksel
- **İki GPU** (T4 x2) DataParallel ile kullanılır
- Doğrulama düzeni v2 ile aynı (aynı sahne grupları ve fold'lar), yani skorlar doğrudan karşılaştırılabilir

v2'den devralınanlar:

| Değişiklik | Neden |
|---|---|
| **Sahne grubu bazlı doğrulama** (StratifiedGroupKFold) | Test yeni kameralardan geliyor; doğrulama da görülmemiş sahnelerden olmalı, yoksa ezber fark edilmez |
| **ConvNeXt-Tiny ImageNet-22k** ağırlıkları (timm) | 14M görüntüyle önceden eğitilmiş, yeni ortamlara daha iyi genelleşir |
| **Doğal çözünürlük 288×384** | Görüntüler zaten 384×288; küçültme/kırpma ile ceylan detayları kaybolmasın |
| **Mixup / CutMix** + **TrivialAugment** | Modeli arka plan yerine hayvana odaklar |
| **Drop path** + **katman bazlı LR azaltma** | Önceden öğrenilmiş bilgiyi korur, overfit'i azaltır |
| **EMA** ağırlıklar | Daha kararlı, daha iyi genelleyen model |
| **K-fold ensemble** (isteğe bağlı) | Fold modellerinin ortalaması: daha yüksek ve daha güvenilir skor |

Kaggle'da: Accelerator = GPU, Internet = On, `train.csv` dataset olarak eklenmiş olmalı. Kendi bilgisayarında: veri `data/` klasöründe.
""")

code("""
import os, time, math, random, json
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
import timm
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV3
from timm.optim import create_optimizer_v2
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score, classification_report, confusion_matrix

CFG = dict(
    model='convnext_small.fb_in22k_ft_in1k',
    group_model='convnext_tiny.fb_in22k_ft_in1k',   # sahne grupları v2 ile aynı kalsın diye
    img_size=(384, 512),     # (H, W) doğal boyutun 1.33 katı; v2: (288, 384)
    batch_size=32 if torch.cuda.device_count() > 1 else 16,   # 2 GPU'da GPU başına 16
    epochs=12,               # tek fold denemesinde val F1 ~6. epoch'ta doydu
    lr=2e-4,                 # en üst katmanın LR'si; alt katmanlar layer_decay ile azalır
    layer_decay=0.85,      # alt katman LR = lr × 0.85^derinlik (en alt ≈ lr/10)
    weight_decay=0.05,
    drop_path=0.3,           # büyük model -> biraz daha güçlü düzenlileştirme
    mixup_alpha=0.2, cutmix_alpha=1.0, mix_prob=0.6,
    mix_off_epochs=2,        # son N epoch mixup/cutmix kapalı (temiz verilerle bitir)
    label_smoothing=0.1,
    ema_decay=0.998,
    n_groups=60,             # sahne (≈kamera) grubu sayısı
    n_folds=5,
    folds_to_run=[0, 1, 2, 3, 4],   # 5-fold ensemble; hızlı deneme için [0]
    seed=42,
    smoke=int(os.environ.get('SMOKE', '0')),
)
if CFG['smoke']:
    CFG.update(img_size=(96, 128), epochs=2, batch_size=8, mix_off_epochs=1, n_groups=10)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(CFG['seed'])

DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
USE_AMP = DEVICE == 'cuda'
NUM_WORKERS = (os.cpu_count() or 2) if DEVICE == 'cuda' else 0   # Mac'te Jupyter içinde worker hata verir
OUT = Path('outputs_v3'); OUT.mkdir(exist_ok=True)
print('device:', DEVICE, '| GPUs:', torch.cuda.device_count(), '| timm', timm.__version__)
""")

md("## 1. Veri")
code("""
INPUT = Path(os.environ.get('DATA_ROOT') or ('/kaggle/input' if Path('/kaggle/input').exists() else 'data'))
def find_csv(name):
    hits = sorted(INPUT.rglob(name)); assert hits, f'{name} bulunamadı: {INPUT}'; return hits[0]

train_df = pd.read_csv(find_csv('train.csv'))
sub_df = pd.read_csv(find_csv('sample_submission.csv'))
img_path = {}
for p in INPUT.rglob('*.jpg'):
    img_path.setdefault(p.stem, str(p))
train_df['path'] = train_df['id'].map(img_path); sub_df['path'] = sub_df['id'].map(img_path)
assert train_df.path.notna().all() and sub_df.path.notna().all(), 'eksik görüntü var'

CLASSES = sorted(train_df.label.unique()); C = len(CLASSES)
train_df['y'] = train_df.label.map({c: i for i, c in enumerate(CLASSES)})
if CFG['smoke']:
    train_df = train_df.groupby('label').head(12).reset_index(drop=True); sub_df = sub_df.head(16)
print(len(train_df), 'train |', len(sub_df), 'test |', CLASSES)
""")

md("""
## 2. Sahne grupları (≈ kameralar)

Veride kamera bilgisi yok. Aynı kameradan gelen kareler aynı arka planı paylaştığı için, önceden eğitilmiş modelin **küçük ve bulanıklaştırılmış** görüntülerden çıkardığı özellikleri kümeleyerek yaklaşık kamera grupları oluşturuyoruz. Bulanıklaştırma hayvan detayını azaltıp sahneyi (ufuk, ağaçlar, ışık) öne çıkarır. Bir grubun tamamı ya eğitimde ya doğrulamada olur.
""")
code("""
GROUPS_CSV = OUT / f"groups_{CFG['n_groups']}{'_smoke' if CFG['smoke'] else ''}.csv"
if GROUPS_CSV.exists():
    train_df = train_df.merge(pd.read_csv(GROUPS_CSV), on='id')
else:
    feat = timm.create_model(CFG['group_model'], pretrained=True, num_classes=0).to(DEVICE).eval()
    scene_tf = T.Compose([T.Resize((72, 96)), T.GaussianBlur(5, sigma=2.0), T.Resize((144, 192)),
                          T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    embs = []
    with torch.no_grad():
        for i in range(0, len(train_df), 64):
            x = torch.stack([scene_tf(Image.open(p).convert('RGB')) for p in train_df.path[i:i+64]]).to(DEVICE)
            embs.append(feat(x).float().cpu().numpy())
    E = normalize(np.concatenate(embs))
    train_df['group'] = AgglomerativeClustering(n_clusters=CFG['n_groups'], linkage='ward').fit_predict(E)
    train_df[['id', 'group']].to_csv(GROUPS_CSV, index=False)
    del feat
sizes = train_df.group.value_counts()
print(f"{train_df.group.nunique()} grup | boyut min/medyan/max: {sizes.min()}/{int(sizes.median())}/{sizes.max()}")

sgkf = StratifiedGroupKFold(n_splits=CFG['n_folds'], shuffle=True, random_state=CFG['seed'])
train_df['fold'] = -1
for f, (_, vi) in enumerate(sgkf.split(train_df, train_df.y, train_df.group)):
    train_df.loc[vi, 'fold'] = f
pd.crosstab(train_df.fold, train_df.label)
""")

md("## 3. Dataset, augmentation, mixup")
code("""
H, W = CFG['img_size']
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
train_tf = T.Compose([
    T.RandomResizedCrop((H, W), scale=(0.5, 1.0), ratio=(1.1, 1.6)),
    T.RandomHorizontalFlip(),
    T.TrivialAugmentWide(),
    T.RandomGrayscale(p=0.1),
    T.ToTensor(), T.Normalize(MEAN, STD),
    T.RandomErasing(p=0.25),
])
eval_tf = T.Compose([T.Resize((H, W)), T.ToTensor(), T.Normalize(MEAN, STD)])

class ImgDS(Dataset):
    def __init__(self, paths, ys, tf): self.paths, self.ys, self.tf = list(paths), ys, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        x = self.tf(Image.open(self.paths[i]).convert('RGB'))
        return (x, self.ys[i]) if self.ys is not None else x

def loader(df, tf, train):
    ys = df.y.values if 'y' in df else None
    return DataLoader(ImgDS(df.path, ys, tf), batch_size=CFG['batch_size'], shuffle=train, drop_last=train,
                      num_workers=NUM_WORKERS, pin_memory=DEVICE == 'cuda')

def make_mixup():
    return Mixup(mixup_alpha=CFG['mixup_alpha'], cutmix_alpha=CFG['cutmix_alpha'], prob=CFG['mix_prob'],
                 label_smoothing=CFG['label_smoothing'], num_classes=C)
""")

md("## 4. Eğitim fonksiyonları")
code("""
def build_model(pretrained=True):
    return timm.create_model(CFG['model'], pretrained=pretrained and not CFG['smoke'],
                             num_classes=C, drop_path_rate=CFG['drop_path']).to(DEVICE)

@torch.no_grad()
def predict(model, dl, tta=True):
    model.eval(); out = []
    for b in dl:
        x = (b[0] if isinstance(b, (list, tuple)) else b).to(DEVICE)
        with torch.autocast('cuda', enabled=USE_AMP):
            p = model(x).float().softmax(1)
            if tta: p = (p + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()

def macro_f1(y, probs): return f1_score(y, probs.argmax(1), average='macro')

def train_fold(fold):
    tr, va = train_df[train_df.fold != fold], train_df[train_df.fold == fold]
    tr_dl, va_dl = loader(tr, train_tf, True), loader(va, eval_tf, False)
    model = build_model()
    net = nn.DataParallel(model) if DEVICE == 'cuda' and torch.cuda.device_count() > 1 else model
    ema = ModelEmaV3(model, decay=CFG['ema_decay'], use_warmup=True)
    opt = create_optimizer_v2(model, 'adamw', lr=CFG['lr'], weight_decay=CFG['weight_decay'],
                              layer_decay=CFG['layer_decay'])
    for g in opt.param_groups:   # timm'in lr_scale'ini torch scheduler'ının göreceği LR'ye uygula
        g['lr'] = CFG['lr'] * g.get('lr_scale', 1.0)
    steps, warm = CFG['epochs'] * len(tr_dl), len(tr_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                             else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    mixup, soft_ce = make_mixup(), SoftTargetCrossEntropy()
    plain_ce = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    best, hist, step = -1, [], 0
    for ep in range(CFG['epochs']):
        use_mix = ep < CFG['epochs'] - CFG['mix_off_epochs']
        net.train(); t0, tot, n = time.time(), 0.0, 0
        for x, y in tr_dl:
            x, y = x.to(DEVICE), torch.as_tensor(y).to(DEVICE)
            with torch.autocast('cuda', enabled=USE_AMP):
                if use_mix:
                    x, ys = mixup(x, y); loss = soft_ce(net(x), ys)
                else:
                    loss = plain_ce(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            ema.update(model, step=step); step += 1
            tot += loss.item() * len(x); n += len(x)
        f1 = macro_f1(va.y.values, predict(ema.module, va_dl, tta=False))
        hist.append(dict(epoch=ep + 1, loss=tot / n, val_f1=f1))
        print(f"fold {fold} | epoch {ep+1:2d} | loss {tot/n:.4f} | val macroF1 (EMA) {f1:.4f} | "
              f"{'mix' if use_mix else 'clean'} | {time.time()-t0:.0f}s", flush=True)
        if f1 > best:
            best = f1; torch.save(ema.module.state_dict(), OUT / f'fold{fold}.pt')
    model.load_state_dict(torch.load(OUT / f'fold{fold}.pt', map_location=DEVICE))
    va_probs = predict(model, va_dl, tta=True)
    te_probs = predict(model, loader(sub_df, eval_tf, False), tta=True)
    print(f"fold {fold} | en iyi val macroF1 (EMA, TTA): {macro_f1(va.y.values, va_probs):.4f}")
    return va.index.values, va_probs, te_probs, pd.DataFrame(hist)
""")

md("## 5. Eğitim")
code("""
oof = np.full((len(train_df), C), np.nan); test_probs, histories = [], {}
for fold in CFG['folds_to_run']:
    idx, va_p, te_p, hist = train_fold(fold)
    oof[idx] = va_p; test_probs.append(te_p); histories[fold] = hist
    np.save(OUT / f'test_probs_fold{fold}.npy', te_p)
""")

md("## 6. Doğrulama analizi (görülmemiş sahne grupları)")
code("""
import matplotlib.pyplot as plt
mask = ~np.isnan(oof[:, 0])
y_val, p_val = train_df.y.values[mask], oof[mask]
print(f"Doğrulama macro F1 ({mask.sum()} görüntü, {len(CFG['folds_to_run'])} fold): {macro_f1(y_val, p_val):.4f}")
print(classification_report(y_val, p_val.argmax(1), labels=range(C), target_names=CLASSES, digits=3, zero_division=0))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for f, h in histories.items():
    ax[0].plot(h.epoch, h.loss, label=f'fold {f}'); ax[1].plot(h.epoch, h.val_f1, label=f'fold {f}')
ax[0].set_title('train loss'); ax[1].set_title('val macro F1 (EMA)'); ax[0].legend(); plt.show()
pd.DataFrame(confusion_matrix(y_val, p_val.argmax(1), labels=range(C)), index=CLASSES, columns=CLASSES)
""")

md("""
## 7. Sınıf eşiği ayarı (macro F1 için, özellikle Grant ceylanı)

Model iki ceylan arasında kararsız kaldığında hep aynı tarafa kayabilir. Her sınıfın log-olasılığına küçük bir sabit (bias) ekleyip OOF tahminlerinde macro F1'i en yükselten değerleri arıyoruz.

**Overfit kontrolü:** bias'lar 4 fold'un OOF'unda bulunup 5. fold'da ölçülür (iç içe CV). Sadece bu dürüst ölçümde kazanç varsa test tahminine uygulanır.
""")
code("""
def tune_bias(logp, y, grid=np.arange(-1.0, 1.01, 0.05), rounds=3):
    b = np.zeros(C)
    for _ in range(rounds):
        for c in range(C):
            scores = []
            for v in grid:
                bb = b.copy(); bb[c] = v
                scores.append(f1_score(y, (logp + bb).argmax(1), average='macro'))
            b[c] = grid[int(np.argmax(scores))]
    return b - b.mean()

logp_all = np.log(np.clip(oof, 1e-8, 1))
folds_done = [f for f in CFG['folds_to_run']]
use_bias, bias = False, np.zeros(C)
if len(folds_done) >= 2:
    nested_pred = np.zeros(len(train_df), dtype=int)
    for f in folds_done:
        tr_m = mask & (train_df.fold.values != f); te_m = mask & (train_df.fold.values == f)
        bf = tune_bias(logp_all[tr_m], train_df.y.values[tr_m])
        nested_pred[te_m] = (logp_all[te_m] + bf).argmax(1)
    f1_raw = macro_f1(y_val, p_val)
    f1_nested = f1_score(y_val, nested_pred[mask], average='macro')
    print(f'OOF macro F1  ayarsız: {f1_raw:.4f} | bias ile (iç içe CV, dürüst): {f1_nested:.4f}')
    bias = tune_bias(logp_all[mask], y_val)
    use_bias = f1_nested > f1_raw + 0.002
    print(pd.Series(bias.round(2), index=CLASSES).to_string())
    print('test tahminine uygulanacak mı:', use_bias)
    if use_bias:
        print(classification_report(y_val, nested_pred[mask], labels=range(C), target_names=CLASSES, digits=3, zero_division=0))
else:
    print('bias ayarı için en az 2 fold gerekir; atlandı')
""")

md("## 8. `submission.csv` (fold ortalaması)")
code("""
avg = np.mean(test_probs, axis=0)
sub = sub_df[['id']].copy()
sub['label'] = [CLASSES[i] for i in avg.argmax(1)]
sub.to_csv('submission_raw.csv', index=False)                      # bias'sız yedek
if use_bias:
    sub['label'] = [CLASSES[i] for i in (np.log(np.clip(avg, 1e-8, 1)) + bias).argmax(1)]
sub.to_csv('submission.csv', index=False)
np.save(OUT / 'oof_probs.npy', oof)
json.dump(dict(cfg=CFG, val_macro_f1=float(macro_f1(y_val, p_val)), bias=bias.tolist(), use_bias=bool(use_bias)),
          open(OUT / 'run_info.json', 'w'), indent=1, default=str)
print('değişen tahmin sayısı (bias):', int((pd.read_csv('submission_raw.csv').label != sub.label).sum()))
print(sub.label.value_counts()); sub.head()
""")

md("""
## Sonraki adımlar
- v2 ile aynı fold'lar kullanıldığı için `outputs_v2/oof_probs.npy` ile bu notebook'un OOF'u ortalanarak v2+v3 ensemble'ı da doğrulanabilir.
- Kaggle skorunu doğrulama skoruyla karşılaştırın: yakınsa bu doğrulamaya güvenebilirsiniz.
- Confusion matrix'te en çok karışan sınıflara bakın (büyük ihtimalle iki ceylan türü).
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]): c["id"] = f"v3c{i:02d}"
out = Path(__file__).resolve().parent.parent / "seng460_wildlife_v3.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
