"""
FINAL TEXT MODEL (Feature-based, Stable, Android-ready)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ============================================================
# STEP 1 — FEATURE SPACE (MATCH ANDROID UI)
# ============================================================

FEATURES = [
    # symptoms
    "itching","redness","scaling","blisters","dry",

    # lesion type
    "patch","plaque","bump","growth",

    # location
    "flexural","extensor","folds","face","hands",

    # borders
    "well_defined","poorly_defined","ring",

    # progression
    "chronic","trigger","spreading","clustered",

    # special signs
    "nail","dimple","bleeding","crusting",

    # continuous features
    "severity","timing"
]

feature_index = {f:i for i,f in enumerate(FEATURES)}

# ============================================================
# STEP 2 — MEDICAL BASE RULES (CORE LOGIC)
# ============================================================

BASE = {
    "atopic_dermatitis": ["itching","dry","scaling","flexural","chronic"],
    "eczema": ["itching","redness","patch","poorly_defined","trigger","crusting"],
    "psoriasis": ["scaling","plaque","well_defined","extensor","bleeding","nail"],
    "seborrheic": ["growth","well_defined"],
    "fungal": ["ring","scaling","folds","spreading"],
     "healthy":[],
    "viral": ["bump","clustered","dimple"]
   
}

# ============================================================
# STEP 3 — SYNTHETIC DATA GENERATION (KEY FIX)
# ============================================================

def generate_sample(label):
    vec = np.zeros(len(FEATURES))

    if label == "healthy":
        # ✅ clean skin = almost no symptoms
        vec[feature_index["severity"]] = random.uniform(0.0, 0.2)
        vec[feature_index["timing"]] = random.uniform(0, 1)
        return vec

    # normal disease logic
    for f in BASE[label]:
        vec[feature_index[f]] = 1

    noise = random.sample(FEATURES[:-2], k=random.randint(1,4))
    for f in noise:
        vec[feature_index[f]] = random.choice([0,1])

    vec[feature_index["severity"]] = random.uniform(0.3, 1.0)
    vec[feature_index["timing"]] = random.uniform(0, 1)

    return vec

# ============================================================
# STEP 4 — BUILD DATASET
# ============================================================

X = []
y = []

SAMPLES_PER_CLASS = 500   # 🔥 increase for better learning

for label in BASE.keys():
    for _ in range(SAMPLES_PER_CLASS):
        X.append(generate_sample(label))
        y.append(label)

X = np.array(X)

le = LabelEncoder()
y = le.fit_transform(y)

num_classes = len(le.classes_)
input_size = X.shape[1]

# ============================================================
# STEP 5 — SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val   = torch.tensor(X_val, dtype=torch.float32)
y_train = torch.tensor(y_train)
y_val   = torch.tensor(y_val)

# ============================================================
# STEP 6 — MODEL
# ============================================================

class TextModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

model = TextModel(input_size, num_classes)

# ============================================================
# STEP 7 — TRAIN SETUP
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

X_train = X_train.to(device)
X_val   = X_val.to(device)
y_train = y_train.to(device)
y_val   = y_val.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', patience=3, factor=0.5
)

# ============================================================
# STEP 8 — TRAIN LOOP (WITH CHECKPOINT + EARLY STOP)
# ============================================================

epochs = 50
patience = 8
counter = 0
best_acc = 0

train_acc_hist, val_acc_hist = [], []
train_loss_hist, val_loss_hist = [], []

for epoch in range(epochs):
    model.train()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    train_pred = outputs.argmax(1)
    train_acc = (train_pred == y_train).float().mean().item()

    model.eval()
    with torch.no_grad():
        val_out = model(X_val)
        val_loss = criterion(val_out, y_val).item()
        val_pred = val_out.argmax(1)
        val_acc = (val_pred == y_val).float().mean().item()

    scheduler.step(val_acc)

    print(f"Epoch {epoch+1} | Train {train_acc:.4f} | Val {val_acc:.4f}")

    train_acc_hist.append(train_acc)
    val_acc_hist.append(val_acc)
    train_loss_hist.append(loss.item())
    val_loss_hist.append(val_loss)

    # ✅ SAVE BEST MODEL
    if val_acc > best_acc:
        best_acc = val_acc
        counter = 0

        torch.save(model.state_dict(), "best_text_model.pth")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_acc": best_acc
        }, "checkpoint.pth")

        print("✅ Best model saved")

    else:
        counter += 1

    # ✅ EARLY STOPPING
    if counter >= patience:
        print("⛔ Early stopping triggered")
        break

print("🔥 Best Validation Accuracy:", best_acc)

# ============================================================
# STEP 9 — CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_val.cpu(), val_pred.cpu())
disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
disp.plot(xticks_rotation=45)
plt.title("Confusion Matrix")
plt.show()

# ============================================================
# STEP 10 — GRAPHS
# ============================================================

plt.plot(train_acc_hist, label="Train Acc")
plt.plot(val_acc_hist, label="Val Acc")
plt.legend()
plt.title("Accuracy")
plt.show()

plt.plot(train_loss_hist, label="Train Loss")
plt.plot(val_loss_hist, label="Val Loss")
plt.legend()
plt.title("Loss")
plt.show()

# ============================================================
# STEP 11 — EXPORT FOR ANDROID (TorchScript)
# ============================================================

model.cpu()
model.eval()

example_input = torch.rand(1, input_size)

traced = torch.jit.trace(model, example_input)
traced.save("text_model_mobile.pt")

print("✅ Model exported for Android")