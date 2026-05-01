"""
Lesion-Focused Skin Disease Classifier  v4-fix  (Windows / GTX 1650)
=====================================================================
Fixes vs v4:
  1. torch.compile() removed  — needs Triton, not available on Windows
  2. GrabCut preprocessing now runs ONCE at startup and is cached to disk
     → DataLoader reads plain JPEGs during training (very fast)
     → Epoch time: ~10-15 min on GTX 1650
  3. num_workers=2  — Windows spawn is slower than Linux fork; 2 is optimal
"""

import pickle, os, random, time
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.multiprocessing as mp
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cv2.setNumThreads(0)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# ═══════════════════════════════════════════════════════════
# 1.  PREPROCESSING
# ═══════════════════════════════════════════════════════════

def remove_hair(img_bgr: np.ndarray) -> np.ndarray:
    gray      = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel    = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat  = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask   = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    mask      = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    return cv2.inpaint(img_bgr, mask, 6, cv2.INPAINT_TELEA)


def grabcut_crop(img_bgr: np.ndarray,
                 pad: float = 0.12,
                 min_frac: float = 0.04) -> np.ndarray:
    h, w   = img_bgr.shape[:2]
    mx, my = max(int(w * 0.12), 5), max(int(h * 0.12), 5)
    rect   = (mx, my, w - 2*mx, h - 2*my)

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    msk = np.zeros((h, w),  np.uint8)

    try:
        cv2.grabCut(img_bgr, msk, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return _centre_crop(img_bgr)

    fg = np.where(
        (msk == cv2.GC_FGD) | (msk == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    k  = np.ones((7, 7), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  k, iterations=1)

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return _centre_crop(img_bgr)

    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < h * w * min_frac:
        return _centre_crop(img_bgr)

    x, y, bw, bh = cv2.boundingRect(largest)
    px, py = int(bw * pad), int(bh * pad)
    x1, y1 = max(0, x-px),     max(0, y-py)
    x2, y2 = min(w, x+bw+px),  min(h, y+bh+py)
    crop = img_bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 else _centre_crop(img_bgr)


def _centre_crop(img: np.ndarray, frac: float = 0.75) -> np.ndarray:
    h, w = img.shape[:2]
    m    = int(min(h, w) * (1 - frac) / 2)
    return img[m:h-m, m:w-m]


def preprocess_to_bgr(img_path: str) -> np.ndarray:
    """Load → hair removal → GrabCut crop. Returns BGR ndarray."""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(img_path)
    cleaned = remove_hair(img_bgr)
    cropped = grabcut_crop(cleaned)
    return cropped


# ═══════════════════════════════════════════════════════════
# 2.  CACHE  — run GrabCut once, save JPEGs to disk
#     During training the DataLoader just reads these JPEGs
# ═══════════════════════════════════════════════════════════

CACHE_DIR = "preprocessed_cache"   # all cropped images land here

def build_cache(df: pd.DataFrame, healthy_label: int,
                force_rebuild: bool = False):
    """
    For every row in df, produce a cached JPEG under CACHE_DIR/.
    Skips images whose cache file already exists (safe to re-run /
    resume after a crash or after fixing the filename bug).
    Returns df with a new column 'cache_path'.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_paths = []

    print(f"\n{'─'*55}")
    print(f"Building preprocessing cache → {CACHE_DIR}/")
    print("Skipping files that are already cached correctly.")
    print(f"{'─'*55}")

    failed = 0
    skipped = 0
    rebuilt = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Cache", ncols=75):
        folder    = ("Healthy_preprocessed"
                     if row["label"] == healthy_label
                     else "PreprocessedDataset")
        src_path  = os.path.join(folder, row["image"])

        # Unique filename: strip ALL path separators (both / and \)
        # so the result is a flat valid filename on Windows and Linux
        safe_img  = row["image"].replace("/", "_").replace("\\", "_")
        safe_name = folder + "_" + safe_img + ".jpg"
        dst_path  = os.path.join(CACHE_DIR, safe_name)
        cache_paths.append(dst_path)

        # Skip only if the file exists AND is a valid non-empty JPEG
        if not force_rebuild and os.path.exists(dst_path) and os.path.getsize(dst_path) > 100:
            skipped += 1
            continue

        try:
            cropped = preprocess_to_bgr(src_path)
            ok = cv2.imwrite(dst_path, cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError("cv2.imwrite returned False")
            rebuilt += 1
        except Exception:
            # Fallback: copy the original image (no GrabCut, but valid file)
            failed += 1
            try:
                img = cv2.imread(src_path)
                if img is not None:
                    cv2.imwrite(dst_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:
                    cv2.imwrite(dst_path,
                                np.zeros((224, 224, 3), np.uint8),
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
            except Exception:
                pass

    df = df.copy()
    df["cache_path"] = cache_paths
    print(f"  ✅ Cache ready  — skipped={skipped}  rebuilt={rebuilt}  "
          f"fallback={failed}  total={len(df)}")
    return df


# ═══════════════════════════════════════════════════════════
# 3.  CBAM
# ═══════════════════════════════════════════════════════════

class ChannelAttn(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx  = nn.AdaptiveMaxPool2d(1)
        self.fc  = nn.Sequential(
            nn.Linear(c, c//r, bias=False), nn.ReLU(),
            nn.Linear(c//r, c, bias=False))
        self.sig = nn.Sigmoid()
    def forward(self, x):
        b, c = x.shape[:2]
        w = self.sig(self.fc(self.avg(x).view(b, c)) +
                     self.fc(self.mx(x).view(b, c))).view(b, c, 1, 1)
        return x * w


class SpatialAttn(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k//2, bias=False)
        self.sig  = nn.Sigmoid()
    def forward(self, x):
        p = torch.cat([x.mean(1, keepdim=True),
                       x.max(1, keepdim=True)[0]], 1)
        return x * self.sig(self.conv(p))


class CBAM(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.ca = ChannelAttn(c, r)
        self.sa = SpatialAttn()
    def forward(self, x):
        return self.sa(self.ca(x))


# ═══════════════════════════════════════════════════════════
# 4.  MODEL  — EfficientNet-B0 + selective unfreeze
# ═══════════════════════════════════════════════════════════
#
#  features[0..4]  ← FROZEN  initially (low-level texture filters)
#  features[5..8]  ← TRAINABLE  (lesion-specific features)
#  CBAM + head     ← TRAINABLE
# ═══════════════════════════════════════════════════════════

FREEZE_UP_TO = 5

class SkinModelB0(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.40):
        super().__init__()
        eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        for i, block in enumerate(eff.features):
            for p in block.parameters():
                p.requires_grad = (i >= FREEZE_UP_TO)

        self.features = eff.features   # (B, 1280, 7, 7) @ 224×224
        self.cbam     = CBAM(1280, r=8)
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.head     = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, 256), nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.pool(x).flatten(1)
        return self.head(x)

    def unfreeze_all(self):
        for p in self.features.parameters():
            p.requires_grad = True
        print("  ✅ All layers unfrozen for full fine-tuning")


# ═══════════════════════════════════════════════════════════
# 5.  FOCAL LOSS
# ═══════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, smoothing=0.10):
        super().__init__()
        self.alpha, self.gamma, self.smoothing = alpha, gamma, smoothing

    def forward(self, logits, targets):
        n = logits.size(1)
        with torch.no_grad():
            sm = torch.full_like(logits, self.smoothing / (n - 1))
            sm.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        lp   = F.log_softmax(logits, dim=1)
        ce   = -(sm * lp).sum(1)
        pt   = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


# ═══════════════════════════════════════════════════════════
# 6.  MIXUP / CUTMIX
# ═══════════════════════════════════════════════════════════

def mixup(imgs, labels, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    return lam*imgs + (1-lam)*imgs[idx], labels, labels[idx], lam

def cutmix(imgs, labels, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    _, _, H, W = imgs.shape
    rw, rh = int(W*np.sqrt(1-lam)), int(H*np.sqrt(1-lam))
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, x2 = max(cx-rw//2, 0), min(cx+rw//2, W)
    y1, y2 = max(cy-rh//2, 0), min(cy+rh//2, H)
    out = imgs.clone()
    out[:, :, y1:y2, x1:x2] = imgs[idx, :, y1:y2, x1:x2]
    lam_adj = 1 - (x2-x1)*(y2-y1) / (H*W)
    return out, labels, labels[idx], lam_adj

def mixed_loss(fn, pred, ya, yb, lam):
    return lam * fn(pred, ya) + (1 - lam) * fn(pred, yb)


# ═══════════════════════════════════════════════════════════
# 7.  DATASET  — reads from cache (plain JPEG, very fast)
# ═══════════════════════════════════════════════════════════

class SkinDataset(Dataset):
    def __init__(self, df, transform):
        # df must have 'cache_path' and 'label' columns
        self.df = df.reset_index(drop=True)
        self.tf = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row["cache_path"]).convert("RGB")
        return self.tf(image), torch.tensor(row["label"], dtype=torch.long)


# ═══════════════════════════════════════════════════════════
# 8.  GRADCAM
# ═══════════════════════════════════════════════════════════

def gradcam(model, img_t, cls_idx, layer, device):
    model.eval()
    x = img_t.unsqueeze(0).to(device).requires_grad_(True)
    acts, grads = [], []
    fh = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    bh = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    model(x)[0, cls_idx].backward()
    fh.remove(); bh.remove()
    if not grads:
        return np.zeros((224, 224))
    cam = torch.relu(
        (grads[0].mean((2, 3), keepdim=True) * acts[0]).sum(1).squeeze())
    cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
    return cam

def focus_score(cam: np.ndarray) -> float:
    h, w = cam.shape
    c = cam[h//4:3*h//4, w//4:3*w//4].sum()
    return float(c / (cam.sum() + 1e-8))


# ═══════════════════════════════════════════════════════════
# 9.  MAIN
# ═══════════════════════════════════════════════════════════

def main():
    torch.set_num_threads(4)
    torch.multiprocessing.set_sharing_strategy("file_system")
    mp.set_start_method("spawn", force=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
        print(f"VRAM  : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    scaler = GradScaler(enabled=(device.type == "cuda"))
    torch.backends.cudnn.benchmark = True

    # ── Data ─────────────────────────────────────────────
    df = pd.read_csv("skin_multimodal_dataset.csv")
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["label"])
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    num_classes   = len(le.classes_)
    healthy_label = int(le.transform(["Healthy"])[0])
    print(f"Classes ({num_classes}): {le.classes_}")

    # ── BUILD CACHE (runs once, skips existing files) ─────
    df = build_cache(df, healthy_label, force_rebuild=False)

    # ── Transforms ───────────────────────────────────────
    train_tf = transforms.Compose([
        transforms.Resize((240, 240)),
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.3, hue=0.07),
        transforms.RandomGrayscale(p=0.10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.30, scale=(0.02, 0.15)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # ── Split ─────────────────────────────────────────────
    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42)

    # Windows: num_workers=2 is the sweet spot
    # (higher values cause IPC overhead with spawn)
    N_WORKERS  = 2
    BATCH_SIZE = 32

    train_loader = DataLoader(
        SkinDataset(train_df, train_tf),
        batch_size=BATCH_SIZE, shuffle=True,
        num_workers=N_WORKERS, pin_memory=True,
        persistent_workers=True, prefetch_factor=2)

    val_loader = DataLoader(
        SkinDataset(val_df, val_tf),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=N_WORKERS, pin_memory=True,
        persistent_workers=True, prefetch_factor=2)

    # ── Model ─────────────────────────────────────────────
    model = SkinModelB0(num_classes, dropout=0.40).to(device)

    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params     : {total/1e6:.2f} M")
    print(f"Trainable params : {trainable/1e6:.2f} M  "
          f"({100*trainable/total:.1f} %)")

    # ── Loss ──────────────────────────────────────────────
    cw   = compute_class_weight("balanced",
                                classes=np.unique(df["label"]),
                                y=df["label"].values)
    cw_t = torch.tensor(cw, dtype=torch.float).to(device)
    criterion = FocalLoss(alpha=cw_t, gamma=2.0, smoothing=0.10)

    # ── Optimiser factories ───────────────────────────────
    def make_optimizer(full_finetune=False):
        if full_finetune:
            return optim.AdamW([
                {"params": model.features.parameters(),
                 "lr": 5e-6, "weight_decay": 1e-4},
                {"params": model.cbam.parameters(),
                 "lr": 2e-5, "weight_decay": 1e-4},
                {"params": model.head.parameters(),
                 "lr": 5e-5, "weight_decay": 1e-4},
            ])
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        return optim.AdamW(trainable_params, lr=3e-4, weight_decay=1e-4)

    EPOCHS         = 60
    UNFREEZE_EPOCH = 20
    PATIENCE       = 10

    optimizer = make_optimizer(full_finetune=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-7)

    # ── Resume ────────────────────────────────────────────
    start_epoch = 0
    best_acc    = 0.0
    no_improve  = 0
    unfrozen    = False
    hist        = {"ta": [], "va": [], "tl": [], "vl": []}

    CKPT = "checkpoint_v4fix.pth"
    if os.path.exists(CKPT):
        print("Resuming from checkpoint…")
        ck = torch.load(CKPT, map_location=device)
        if "model_state" in ck:
            model.load_state_dict(ck["model_state"])
            hist        = ck.get("hist", hist)
            start_epoch = ck.get("epoch", 0) + 1
            best_acc    = max(hist["va"]) if hist["va"] else 0.0
            unfrozen    = ck.get("unfrozen", False)
            if unfrozen:
                model.unfreeze_all()
                optimizer = make_optimizer(full_finetune=True)
            print(f"  epoch={start_epoch}  best={best_acc:.4f}")

    target_layer = model.features[-1]

    # ── Training loop ─────────────────────────────────────
    for epoch in range(start_epoch, EPOCHS):

        # Phase 2 switch
        if epoch == UNFREEZE_EPOCH and not unfrozen:
            model.unfreeze_all()
            optimizer  = make_optimizer(full_finetune=True)
            scheduler  = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2, eta_min=1e-7)
            scaler     = GradScaler(enabled=(device.type == "cuda"))
            unfrozen   = True
            no_improve = 0

        phase = "full fine-tune" if unfrozen else f"frozen 0-{FREEZE_UP_TO-1}"
        print(f"\n{'═'*55}")
        print(f"Epoch {epoch+1}/{EPOCHS}  [{phase}]")
        t0 = time.time()

        # ── TRAIN ─────────────────────────────────────────
        model.train()
        t_total = t_correct = t_loss_sum = 0

        for imgs, lbls in tqdm(train_loader, desc="  Train", ncols=75):
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            r = random.random()
            if r < 0.40:
                imgs, ya, yb, lam = mixup(imgs, lbls)
            elif r < 0.75:
                imgs, ya, yb, lam = cutmix(imgs, lbls)
            else:
                ya = yb = lbls; lam = 1.0

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device.type):
                out  = model(imgs)
                loss = mixed_loss(criterion, out, ya, yb, lam)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            t_loss_sum += loss.item()
            _, pred     = out.max(1)
            t_total    += lbls.size(0)
            t_correct  += (pred == lbls).sum().item()

        train_acc  = t_correct / t_total
        train_loss = t_loss_sum / len(train_loader)

        # ── VALIDATION ────────────────────────────────────
        model.eval()
        v_total = v_correct = v_loss_sum = 0

        with torch.no_grad():
            for imgs, lbls in tqdm(val_loader, desc="  Val  ", ncols=75):
                imgs, lbls = imgs.to(device), lbls.to(device)
                with autocast(device_type=device.type):
                    out  = model(imgs)
                    loss = criterion(out, lbls)
                v_loss_sum += loss.item()
                _, pred     = out.max(1)
                v_total    += lbls.size(0)
                v_correct  += (pred == lbls).sum().item()

        val_acc  = v_correct / v_total
        val_loss = v_loss_sum / len(val_loader)
        scheduler.step()

        elapsed = (time.time() - t0) / 60
        hist["ta"].append(train_acc); hist["tl"].append(train_loss)
        hist["va"].append(val_acc);   hist["vl"].append(val_loss)

        print(f"  Train  loss={train_loss:.4f}  acc={train_acc:.4f}")
        print(f"  Val    loss={val_loss:.4f}  acc={val_acc:.4f}  "
              f"best={best_acc:.4f}")
        print(f"  ⏱  Epoch time: {elapsed:.1f} min")

        # GradCAM log every 5 epochs
        if (epoch + 1) % 5 == 0:
            try:
                s_img, s_lbl = val_loader.dataset[0]
                cam   = gradcam(model, s_img, s_lbl.item(),
                                target_layer, device)
                score = focus_score(cv2.resize(cam, (224, 224)))
                icon  = "✅ LESION" if score > 0.40 else "⚠️  BG"
                print(f"  🔍 GradCAM focus score: {score:.2f}  {icon}")
            except Exception as e:
                print(f"  GradCAM skipped ({e})")

        # Save best
        if val_acc > best_acc:
            best_acc   = val_acc
            no_improve = 0
            torch.save(model.state_dict(), "best_skin_model_v4.pth")
            print(f"  ✅ Best model saved  (val_acc={best_acc:.4f})")
        else:
            no_improve += 1
            print(f"  No improvement {no_improve}/{PATIENCE}")

        if no_improve >= PATIENCE:
            print("Early stopping.")
            break

        torch.save({
            "epoch":           epoch,
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "hist":            hist,
            "unfrozen":        unfrozen,
        }, CKPT)

    torch.save(model.state_dict(), "skin_model_v4_final.pth")
    print("\n✅ Training complete.")
    print(f"🏆  Best val accuracy: {best_acc:.4f}")

    # ── PLOTS ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(hist["ta"], label="Train"); axes[0].plot(hist["va"], label="Val")
    axes[0].axvline(min(UNFREEZE_EPOCH, len(hist["ta"])-1),
                    ls="--", c="gray", label="Unfreeze")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(hist["tl"], label="Train"); axes[1].plot(hist["vl"], label="Val")
    axes[1].axvline(min(UNFREEZE_EPOCH, len(hist["tl"])-1),
                    ls="--", c="gray", label="Unfreeze")
    axes[1].set_title("Loss"); axes[1].legend()
    plt.tight_layout()
    plt.savefig("training_curves_v4.png", dpi=120)
    print("Saved training_curves_v4.png")

    # ── CONFUSION MATRIX  (final eval with TTA) ───────────
    print("\nFinal eval with TTA…")
    model.load_state_dict(
        torch.load("best_skin_model_v4.pth", map_location=device))
    model.eval()

    tta_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
    ])

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(val_loader, desc="  TTA", ncols=75):
            logits = sum(
                model(torch.stack([tta_tf(i) for i in imgs]).to(device))
                for _ in range(4)) / 4
            _, pr = logits.max(1)
            all_preds.extend(pr.cpu().numpy())
            all_labels.extend(lbls.numpy())

    tta_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"🏆  TTA val accuracy: {tta_acc:.4f}")

    cm   = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot(
        ax=ax, cmap="Blues", xticks_rotation=45)
    plt.tight_layout()
    plt.savefig("confusion_matrix_v4.png", dpi=120)
    print("Saved confusion_matrix_v4.png")

    # ── GRADCAM GALLERY ───────────────────────────────────
    os.makedirs("gradcam_v4", exist_ok=True)
    mean_n = np.array([0.485, 0.456, 0.406])
    std_n  = np.array([0.229, 0.224, 0.225])

    for i in range(min(12, len(val_loader.dataset))):
        img_t, lbl = val_loader.dataset[i]
        img_np  = np.clip(img_t.permute(1,2,0).numpy() * std_n + mean_n, 0, 1)
        img_bgr = cv2.cvtColor((img_np * 255).astype(np.uint8),
                               cv2.COLOR_RGB2BGR)

        with torch.no_grad():
            prob     = torch.softmax(
                model(img_t.unsqueeze(0).to(device)), 1)
            conf, pc = prob.max(1)

        pc, conf = pc.item(), conf.item()
        cam      = gradcam(model, img_t, pc, target_layer, device)
        cam_r    = cv2.resize(cam, (img_bgr.shape[1], img_bgr.shape[0]))
        heat     = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
        ovly     = cv2.addWeighted(img_bgr, 0.55, heat, 0.45, 0)
        pl       = le.inverse_transform([pc])[0]
        tl       = le.inverse_transform([lbl.item()])[0]
        sc       = focus_score(cam_r)
        col      = (0, 255, 0) if pc == lbl.item() else (0, 0, 255)

        cv2.putText(ovly, f"P:{pl}({conf:.2f})", (4, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.putText(ovly, f"T:{tl} fs={sc:.2f}", (4, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(f"gradcam_v4/s{i:02d}_T{tl}_P{pl}.jpg", ovly)

    print("GradCAM gallery → ./gradcam_v4/")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()