"""
Export skin model with CAM output for Android
==============================================
Produces TWO .pt files:
  1. skin_model_android.pt   — standard inference (logits only)
  2. skin_cam_android.pt     — returns (logits, cam_map 7×7)

The cam_map is a class-discriminative activation map computed as:
  • Take post-CBAM feature maps  (1, 1280, 7, 7)
  • Project each spatial location through head weights → per-class score
  • Select the predicted class channel → ReLU + normalize → (7, 7)
This is a gradient-free CAM variant that works with TorchScript on Android.

Run: python export_models.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from torchvision import models

NUM_CLASSES = 7
DROPOUT     = 0.40
PTH_PATH    = "best_skin_model_v4.pth"


# ═══════════════════════════════════════════════════════════
# Exact architecture from training (must match train_v4_fixed.py)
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

class SkinModelB0(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.40):
        super().__init__()
        eff = models.efficientnet_b0(weights=None)
        self.features = eff.features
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


# ═══════════════════════════════════════════════════════════
# CAM wrapper — returns (logits, cam_7x7)
#
# How it works:
#   post-CBAM features: (1, 1280, 7, 7)
#   head linear layer 1 weights: (256, 1280)
#   head linear layer 2 weights: (7,   256)
#
#   Composed weight for class c:
#     W_cam[c, :] = W2[c, :] @ W1  →  shape (1280,)
#
#   cam[c, h, w] = ReLU( sum_k( W_cam[c,k] * feat[k,h,w] ) )
#
#   This is standard Class Activation Mapping (Zhou et al.)
#   extended through 2 linear layers — gradient-free, works on Android.
# ═══════════════════════════════════════════════════════════

class SkinModelWithCAM(nn.Module):
    def __init__(self, base: SkinModelB0):
        super().__init__()
        self.features = base.features
        self.cbam     = base.cbam
        self.pool     = base.pool
        self.head     = base.head   # kept for logit output

        # Extract the two linear layers from head
        # head = [Dropout, Linear(1280→256), SiLU, Dropout, Linear(256→7)]
        # indices:   0        1                2      3        4
        lin1: nn.Linear = base.head[1]  # 1280 → 256
        lin2: nn.Linear = base.head[4]  # 256  → 7

        # Pre-compute composed weight matrix: (7, 1280)
        # W_cam = W2 @ W1  (no bias in CAM — bias shifts all locations equally)
        with torch.no_grad():
            self.cam_weights = nn.Parameter(
                lin2.weight @ lin1.weight,   # (7, 1280)
                requires_grad=False
            )

    def forward(self, x: torch.Tensor):
        # Feature extraction
        feat      = self.features(x)        # (1, 1280, 7, 7)
        feat_cbam = self.cbam(feat)         # (1, 1280, 7, 7)

        # Standard logit path
        pooled = self.pool(feat_cbam).flatten(1)   # (1, 1280)
        logits = self.head(pooled)                 # (1, 7)

        # CAM: einsum over channel dim → (1, 7, 7, 7)
        # cam_weights: (7, 1280), feat_cbam: (1, 1280, 7, 7)
        # result[b, c, h, w] = sum_k( W[c,k] * feat[b,k,h,w] )
        cam_all = torch.einsum('ck,bkhw->bchw', self.cam_weights, feat_cbam)
        # (1, 7, 7, 7)

        # Pick the predicted class channel
        pred_class = logits.argmax(dim=1)           # (1,)
        # Gather: (1, 1, 7, 7)
        idx = pred_class.view(1, 1, 1, 1).expand(1, 1, cam_all.size(2), cam_all.size(3))
        cam = cam_all.gather(1, idx).squeeze(1)     # (1, 7, 7)

        # ReLU + normalize to [0,1]
        cam = torch.relu(cam)
        cam_max = cam.flatten(1).max(dim=1)[0].view(1, 1, 1) + 1e-8
        cam = cam / cam_max                         # (1, 7, 7)

        return logits, cam.squeeze(0)               # (1,7), (7,7)


# ═══════════════════════════════════════════════════════════
# Load weights
# ═══════════════════════════════════════════════════════════

def load_base_model() -> SkinModelB0:
    model = SkinModelB0(NUM_CLASSES, DROPOUT)
    state = torch.load(PTH_PATH, map_location="cpu")
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    state = {k.replace("module.", "").replace("_orig_mod.", ""): v
             for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded weights from {PTH_PATH}")
    return model


def export(model: nn.Module, path: str, dummy: torch.Tensor, label: str):
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy)
    try:
        from torch.utils.mobile_optimizer import optimize_for_mobile
        traced = optimize_for_mobile(traced)
        print(f"  Mobile optimisation applied")
    except ImportError:
        pass
    traced.save(path)
    print(f"  Saved → {path}")

    # Sanity check
    loaded = torch.jit.load(path, map_location="cpu")
    loaded.eval()
    with torch.no_grad():
        out = loaded(dummy)
    if isinstance(out, tuple):
        print(f"  {label} output shapes: {[list(o.shape) for o in out]}")
    else:
        print(f"  {label} output shape : {list(out.shape)}")
    print(f"  ✅ {label} OK")


def main():
    dummy = torch.zeros(1, 3, 224, 224)
    base  = load_base_model()

    print("\n── Export 1: standard inference model ──")
    export(base, "skin_model_android.pt", dummy, "skin_model_android")

    print("\n── Export 2: CAM model ──")
    cam_model = SkinModelWithCAM(base)
    cam_model.eval()
    export(cam_model, "skin_cam_android.pt", dummy, "skin_cam_android")

    # Print class mapping
    try:
        with open("label_encoder.pkl", "rb") as f:
            le = pickle.load(f)
        print("\nClass index → label:")
        for i, c in enumerate(le.classes_):
            print(f"  {i}  →  {c}")
    except FileNotFoundError:
        pass

    print("\n✅  Done. Copy both .pt files into your Android project's assets/ folder.")
    print("    skin_model_android.pt  — use for fast inference (imageModule)")
    print("    skin_cam_android.pt    — use when you need the heatmap (camModule)")


if __name__ == "__main__":
    main()