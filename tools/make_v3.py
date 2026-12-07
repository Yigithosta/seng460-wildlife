"""Generates seng460_wildlife_v3.ipynb. Run: .venv/bin/python tools/make_v3.py"""
import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# SENG 460 – Wildlife Camera-Trap Classification · v3

**v2:** ConvNeXt-Tiny, 288×384, 5-fold. Doğrulama macro F1 **0.877**, Kaggle public **0.825**. Aradaki fark, test kameralarının eğitimdekilerden daha farklı olduğunu gösteriyor. v3'ün hedefi bu farkı kapatmak.

| Değişiklik | Neden |
|---|---|
| **ConvNeXt-Base, CLIP (LAION-2B) ön eğitimi** | 2 milyar internet görüntüsüyle eğitilmiş modeller yeni ortamlara (kamera, ışık, arka plan) ImageNet modellerinden çok daha iyi genelleşir |
| **384×512 çözünürlük** | Model 384px'te eğitilmiş; ceylanları ayıran küçük detaylar (kuyruk üstü beyaz bölge, yan şerit, boynuz) uzaktaki hayvanlarda kaybolmasın |
| **Dengeli test ataması** | Kurallara göre test setinde her sınıftan tam 300 görüntü var. Tahminler bu dağılıma zorlanır (en olası dengeli atama). Fayda OOF'ta dürüstçe ölçülür |
| **Test üzerinde self-training (pseudo-label)** | 1. aşamanın en emin olduğu test tahminleri eğitime eklenir; model yeni kameraların arka planlarına uyum sağlar. Elle etiketleme yok, tamamen otomatik |
| **İki GPU** (DataParallel) | Kaggle T4 x2'nin ikisi de kullanılır |

Doğrulama düzeni v2 ile birebir aynı (aynı sahne grupları ve fold'lar), skorlar doğrudan karşılaştırılabilir.

**Çıktılar:** `submission_stage1.csv` (5-fold + dengeli atama) ve `submission.csv` (+ self-training). İkisi ayrı ayrı gönderilip karşılaştırılabilir.

Kaggle'da: Accelerator = GPU T4 x2, Internet = On, `train.csv` dataset olarak eklenmiş olmalı.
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
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score, classification_report, confusion_matrix

T_START = time.time()
CFG = dict(
    model='convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384',
    group_model='convnext_tiny.fb_in22k_ft_in1k',   # sahne grupları v2 ile aynı kalsın diye
    img_size=(384, 512),     # (H, W)
    batch_size=16,           # 2 GPU'da GPU başına 8
    epochs=10,
    lr=1.5e-4,               # en üst katmanın LR'si; alt katmanlar layer_decay ile azalır
    layer_decay=0.8,
    weight_decay=0.05,
    drop_path=0.3,
    mixup_alpha=0.2, cutmix_alpha=1.0, mix_prob=0.6,
    mix_off_epochs=2,        # son N epoch mixup/cutmix kapalı
    label_smoothing=0.1,
    ema_decay=0.998,
    n_groups=60, n_folds=5,
    folds_to_run=[0, 1, 2, 3, 4],
    # 2. aşama: test üzerinde self-training
    pseudo=True,
    pseudo_frac=0.6,         # her sınıfta en emin %60'lık test tahmini eğitime eklenir
    pseudo_models=2,         # tüm veri + pseudo ile eğitilen model sayısı (farklı seed)
    pseudo_weight=0.6,       # final olasılık = 0.6 * aşama2 + 0.4 * aşama1
    time_budget_h=10.5,      # Kaggle 12 saat sınırı; aşırı yaklaşırsa 2. aşama kısaltılır
    seed=42,
    smoke=int(os.environ.get('SMOKE', '0')),
)
if CFG['smoke']:
    CFG.update(img_size=(96, 128), epochs=2, batch_size=8, mix_off_epochs=1, n_groups=10, pseudo_models=1,
               model='convnext_tiny.fb_in22k_ft_in1k')

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(CFG['seed'])

DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
USE_AMP = DEVICE == 'cuda'
N_GPU = torch.cuda.device_count() if DEVICE == 'cuda' else 0
NUM_WORKERS = (os.cpu_count() or 2) if DEVICE == 'cuda' else 0
OUT = Path('outputs_v3'); OUT.mkdir(exist_ok=True)
def elapsed_h(): return (time.time() - T_START) / 3600
print('device:', DEVICE, '| GPUs:', N_GPU, '| timm', timm.__version__)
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
    train_df = train_df.groupby('label').head(12).reset_index(drop=True); sub_df = sub_df.head(36)
print(len(train_df), 'train |', len(sub_df), 'test |', CLASSES)
""")

md("""
## 2. Sahne grupları (≈ kameralar)

v2 ile aynı yöntem ve aynı model: küçük, bulanıklaştırılmış görüntülerin özellikleri kümelenir. Bir grubun tamamı ya eğitimde ya doğrulamada olur.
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
_cfg = timm.create_model(CFG['model'], pretrained=False).pretrained_cfg
MEAN, STD = tuple(_cfg['mean']), tuple(_cfg['std'])   # CLIP modelleri farklı normalizasyon kullanır
print('mean/std:', MEAN, STD)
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
                      num_workers=NUM_WORKERS, pin_memory=DEVICE == 'cuda', persistent_workers=NUM_WORKERS > 0)

def make_mixup():
    return Mixup(mixup_alpha=CFG['mixup_alpha'], cutmix_alpha=CFG['cutmix_alpha'], prob=CFG['mix_prob'],
                 label_smoothing=CFG['label_smoothing'], num_classes=C)
""")

md("""
## 4. Dengeli atama

Test setinde her sınıftan eşit sayıda görüntü var. Olasılıklardan, her sınıfa eşit sayıda görüntü düşecek şekilde toplam log-olasılığı en yüksek atamayı (Macar algoritması) buluyoruz. Model yeni kameralarda bir sınıfa kaydığında (ör. v2 testte 328 Grant, 266 impala tahmin etti) bunu düzeltir.
""")
code("""
def balanced_assign(probs, counts=None):
    n = len(probs)
    if counts is None:
        counts = np.full(C, n // C); counts[:n - counts.sum()] += 1
    cols = np.repeat(np.arange(C), counts)                      # her sınıf için 'koltuk'
    cost = -np.log(np.clip(probs, 1e-9, 1))[:, cols]
    r, c = linear_sum_assignment(cost)
    out = np.empty(n, dtype=int); out[r] = cols[c]
    return out
""")

md("## 5. Eğitim fonksiyonları")
code("""
def build_model(pretrained=True):
    return timm.create_model(CFG['model'], pretrained=pretrained, num_classes=C,
                             drop_path_rate=CFG['drop_path']).to(DEVICE)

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

def macro_f1(y, pred): return f1_score(y, pred, average='macro')

def train_model(tr, va=None, tag='', seed=0):
    seed_all(CFG['seed'] + seed)
    tr_dl = loader(tr, train_tf, True)
    va_dl = loader(va, eval_tf, False) if va is not None else None
    model = build_model()
    net = nn.DataParallel(model) if N_GPU > 1 else model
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
    best, hist, step, ckpt = -1, [], 0, OUT / f'{tag}.pt'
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
        if va_dl is not None:
            f1 = macro_f1(va.y.values, predict(ema.module, va_dl, tta=False).argmax(1))
            hist.append(dict(epoch=ep + 1, loss=tot / n, val_f1=f1))
            print(f"{tag} | epoch {ep+1:2d} | loss {tot/n:.4f} | val macroF1 (EMA) {f1:.4f} | "
                  f"{'mix' if use_mix else 'clean'} | {time.time()-t0:.0f}s | toplam {elapsed_h():.2f} sa", flush=True)
            if f1 > best:
                best = f1; torch.save(ema.module.state_dict(), ckpt)
        else:
            print(f"{tag} | epoch {ep+1:2d} | loss {tot/n:.4f} | {'mix' if use_mix else 'clean'} | "
                  f"{time.time()-t0:.0f}s | toplam {elapsed_h():.2f} sa", flush=True)
    if va_dl is None:
        torch.save(ema.module.state_dict(), ckpt)   # doğrulama yok: son EMA ağırlıkları
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    va_probs = predict(model, va_dl, tta=True) if va_dl is not None else None
    te_probs = predict(model, loader(sub_df, eval_tf, False), tta=True)
    del net, ema, opt; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
    return va_probs, te_probs, pd.DataFrame(hist)
""")

md("## 6. Aşama 1: 5-fold eğitim")
code("""
oof = np.full((len(train_df), C), np.nan); test_probs, histories = [], {}
for fold in CFG['folds_to_run']:
    va_mask = train_df.fold == fold
    va_p, te_p, hist = train_model(train_df[~va_mask], train_df[va_mask], tag=f'fold{fold}')
    oof[va_mask.values] = va_p; test_probs.append(te_p); histories[fold] = hist
    np.save(OUT / f'test_probs_fold{fold}.npy', te_p)
    print(f"fold {fold} | en iyi val macroF1 (EMA, TTA): {macro_f1(train_df.y.values[va_mask], va_p.argmax(1)):.4f}")
np.save(OUT / 'oof_probs.npy', oof)
stage1 = np.mean(test_probs, axis=0); np.save(OUT / 'test_probs_stage1.npy', stage1)
""")

md("## 7. Doğrulama analizi ve dengeli atamanın etkisi (OOF)")
code("""
import matplotlib.pyplot as plt
mask = ~np.isnan(oof[:, 0])
y_val, p_val = train_df.y.values[mask], oof[mask]
f1_argmax = macro_f1(y_val, p_val.argmax(1))
# Dengeli atama her fold'da ayrı uygulanır (fold'un gerçek sınıf sayılarıyla, testteki bilinen 300'ler gibi)
bal_pred = np.empty(len(train_df), dtype=int)
for f in CFG['folds_to_run']:
    m = mask & (train_df.fold.values == f)
    bal_pred[m] = balanced_assign(oof[m], np.bincount(train_df.y.values[m], minlength=C))
f1_bal = macro_f1(y_val, bal_pred[mask])
print(f"OOF macro F1 | argmax: {f1_argmax:.4f} | dengeli atama: {f1_bal:.4f}  ({mask.sum()} görüntü)")
USE_BALANCED = f1_bal >= f1_argmax
print('testte dengeli atama kullanılacak mı:', USE_BALANCED)
print(classification_report(y_val, (bal_pred[mask] if USE_BALANCED else p_val.argmax(1)),
                            labels=range(C), target_names=CLASSES, digits=3, zero_division=0))
if histories and len(next(iter(histories.values()))):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for f, h in histories.items():
        ax[0].plot(h.epoch, h.loss, label=f'fold {f}'); ax[1].plot(h.epoch, h.val_f1, label=f'fold {f}')
    ax[0].set_title('train loss'); ax[1].set_title('val macro F1 (EMA)'); ax[0].legend(); plt.show()
pd.DataFrame(confusion_matrix(y_val, p_val.argmax(1), labels=range(C)), index=CLASSES, columns=CLASSES)
""")

code("""
def to_labels(probs):
    return balanced_assign(probs) if USE_BALANCED else probs.argmax(1)

s1 = sub_df[['id']].copy(); s1['label'] = [CLASSES[i] for i in to_labels(stage1)]
s1.to_csv('submission_stage1.csv', index=False)
s1.to_csv('submission.csv', index=False)          # 2. aşama başarısız olursa yine bir submission olsun
print('aşama 1 test dağılımı (argmax):', dict(zip(CLASSES, np.bincount(stage1.argmax(1), minlength=C))))
print(s1.label.value_counts().to_dict(), f'| süre {elapsed_h():.2f} sa')
""")

md("""
## 8. Aşama 2: test üzerinde self-training

Aşama 1'in dengeli tahminlerinden her sınıfta en emin olunan `pseudo_frac` kadarı etiketli veri gibi eğitime eklenir; tüm eğitim verisi + bu görüntülerle `pseudo_models` model eğitilir. Modeller yeni kameraların arka planlarını da görmüş olur. Etiketler tamamen modelden gelir (elle etiketleme yok).

Bu aşama OOF ile ölçülemez (test görüntüleri kullanılıyor). Bu yüzden iki dosya da kaydedilir; Kaggle'da ikisini karşılaştırın.
""")
code("""
stage2_probs = []
if CFG['pseudo']:
    lab = to_labels(stage1); conf = stage1[np.arange(len(stage1)), lab]
    keep = np.zeros(len(stage1), bool)
    for c in range(C):
        idx = np.where(lab == c)[0]
        keep[idx[np.argsort(-conf[idx])[:int(len(idx) * CFG['pseudo_frac'])]]] = True
    pseudo_df = sub_df.loc[keep, ['id', 'path']].copy(); pseudo_df['y'] = lab[keep]
    print('pseudo-label sayısı:', len(pseudo_df), dict(zip(CLASSES, np.bincount(pseudo_df.y, minlength=C))))
    full = pd.concat([train_df[['id', 'path', 'y']], pseudo_df], ignore_index=True)
    per_model_h = elapsed_h() / max(1, len(CFG['folds_to_run'])) * len(full) / (0.8 * len(train_df))
    for k in range(CFG['pseudo_models']):
        if elapsed_h() + per_model_h > CFG['time_budget_h']:
            print(f'zaman bütçesi doldu ({elapsed_h():.2f} sa), kalan pseudo modeller atlanıyor'); break
        _, te_p, _ = train_model(full, None, tag=f'pseudo{k}', seed=100 + k)
        stage2_probs.append(te_p); np.save(OUT / f'test_probs_pseudo{k}.npy', te_p)

if stage2_probs:
    final = CFG['pseudo_weight'] * np.mean(stage2_probs, 0) + (1 - CFG['pseudo_weight']) * stage1
else:
    final = stage1
np.save(OUT / 'test_probs_final.npy', final)
sub = sub_df[['id']].copy(); sub['label'] = [CLASSES[i] for i in to_labels(final)]
sub.to_csv('submission.csv', index=False)
print('aşama 1 ile farklı tahmin:', int((sub.label.values != s1.label.values).sum()))
json.dump(dict(cfg=CFG, oof_f1_argmax=float(f1_argmax), oof_f1_balanced=float(f1_bal),
               use_balanced=bool(USE_BALANCED), n_pseudo_models=len(stage2_probs), hours=elapsed_h()),
          open(OUT / 'run_info.json', 'w'), indent=1, default=str)
print(sub.label.value_counts().to_dict(), f'| toplam süre {elapsed_h():.2f} sa'); sub.head()
""")

md("""
## Sonraki adımlar
- `submission_stage1.csv` ve `submission.csv`'yi ayrı ayrı gönderip public skoru karşılaştırın.
- v2 ile aynı fold'lar kullanıldığı için `outputs_v2/oof_probs.npy` ile bu notebook'un OOF'u ortalanarak v2+v3 ensemble'ı doğrulanabilir.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]): c["id"] = f"v3c{i:02d}"
out = Path(__file__).resolve().parent.parent / "seng460_wildlife_v3.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
