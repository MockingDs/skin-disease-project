import os
import random
import torch
torch.backends.mkldnn.enabled = False   # 🔥 MKLDNN FIX

import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from torch.amp import autocast, GradScaler
import torch.multiprocessing as mp
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 🔥 Windows multiprocessing fixes
torch.multiprocessing.set_sharing_strategy('file_system')
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# =========================
# DATASET
# =========================
class SkinDataset(Dataset):
    def __init__(self, skin_paths, nonskin_paths, transform):
        self.data = []
        self.transform = transform

        for p in skin_paths:
            self.data.append((p, 1))

        for p in nonskin_paths:
            self.data.append((p, 0))

        random.shuffle(self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]

        try:
            img = Image.open(path).convert("RGB")
        except:
            # retry another sample instead of crashing
            return self.__getitem__(random.randint(0, len(self.data)-1))

        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


# =========================
# LOAD PATHS
# =========================
def load_skin_paths():
    paths = []

    for cls in os.listdir("PreprocessedDataset"):
        cls_path = os.path.join("PreprocessedDataset", cls)
        for img in os.listdir(cls_path):
            paths.append(os.path.join(cls_path, img))

    for img in os.listdir("Healthy_preprocessed"):
        paths.append(os.path.join("Healthy_preprocessed", img))

    return paths


def load_coco_paths(limit=None):
    root = "coco2017/train2017"
    paths = [os.path.join(root, img) for img in os.listdir(root)]

    if limit:
        paths = random.sample(paths, limit)

    return paths


# =========================
# MODEL
# =========================
class SkinBinaryModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        # freeze backbone
        for p in self.model.parameters():
            p.requires_grad = False

        # unfreeze last layers
        for layer in self.model.features[-3:]:
            for p in layer.parameters():
                p.requires_grad = True

        self.model.classifier[1] = nn.Linear(self.model.last_channel, 2)

    def forward(self, x):
        return self.model(x)


# =========================
# MAIN
# =========================
def main():
    mp.set_start_method("spawn", force=True)
    torch.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    scaler = GradScaler("cuda")
    torch.backends.cudnn.benchmark = True

    # =========================
    # DATA
    # =========================
    skin_paths = load_skin_paths()
    nonskin_paths = load_coco_paths(limit=len(skin_paths)//2)

    print("Skin:", len(skin_paths))
    print("Non-Skin:", len(nonskin_paths))

    train_skin, val_skin = train_test_split(skin_paths, test_size=0.2, random_state=42)
    train_non, val_non = train_test_split(nonskin_paths, test_size=0.2, random_state=42)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3,0.3,0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = SkinDataset(train_skin, train_non, train_tf)
    val_ds   = SkinDataset(val_skin, val_non, val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=16,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )

    # =========================
    # MODEL
    # =========================
    model = SkinBinaryModel().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam([
        {"params": model.model.features[-3:].parameters(), "lr": 3e-5},
        {"params": model.model.classifier.parameters(), "lr": 1e-3}
    ])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.3
    )

    # =========================
    # CHECKPOINT LOAD
    # =========================
    start_epoch = 0
    best_acc = 0

    train_acc_hist, val_acc_hist = [], []
    train_loss_hist, val_loss_hist = [], []

    if os.path.exists("skin_binary_checkpoint.pth"):
        print("Loading checkpoint...")
        ckpt = torch.load("skin_binary_checkpoint.pth", map_location=device)

        if "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])

            start_epoch = ckpt["epoch"] + 1
            train_acc_hist = ckpt["train_acc"]
            val_acc_hist = ckpt["val_acc"]
            train_loss_hist = ckpt["train_loss"]
            val_loss_hist = ckpt["val_loss"]

            best_acc = max(val_acc_hist)
            print("Resumed from epoch", start_epoch)
        else:
            model.load_state_dict(ckpt)
            print("Loaded weights only")

    # =========================
    # TRAIN
    # =========================
    patience = 5
    counter = 0

    for epoch in range(start_epoch, 30):
        print(f"\nEpoch {epoch+1}")

        # TRAIN
        model.train()
        total, correct, running_loss = 0, 0, 0

        for imgs, labels in tqdm(train_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with autocast(device_type="cuda"):
                out = model(imgs)
                loss = criterion(out, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            _, pred = torch.max(out, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()

        train_acc = correct / total
        train_loss = running_loss / len(train_loader)

        # VALIDATION
        model.eval()
        total, correct, val_loss_sum = 0, 0, 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)

                with autocast(device_type="cuda"):
                    out = model(imgs)
                    loss = criterion(out, labels)

                val_loss_sum += loss.item()

                probs = torch.softmax(out, dim=1)
                pred = (probs[:,1] > 0.6).long()

                total += labels.size(0)
                correct += (pred == labels).sum().item()

        val_acc = correct / total
        val_loss = val_loss_sum / len(val_loader)

        scheduler.step(val_acc)

        train_acc_hist.append(train_acc)
        val_acc_hist.append(val_acc)
        train_loss_hist.append(train_loss)
        val_loss_hist.append(val_loss)

        print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        # SAVE BEST
        if val_acc > best_acc:
            best_acc = val_acc
            counter = 0
            torch.save(model.state_dict(), "skin_binary_best.pth")
            print("🔥 Best model saved")
        else:
            counter += 1

        if counter >= patience:
            print("⛔ Early stopping triggered")
            break

        # CHECKPOINT
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "train_acc": train_acc_hist,
            "val_acc": val_acc_hist,
            "train_loss": train_loss_hist,
            "val_loss": val_loss_hist
        }, "skin_binary_checkpoint.pth")

    print("Training complete")

    # =========================
    # PLOTS
    # =========================
    plt.figure()
    plt.plot(train_acc_hist, label="Train Acc")
    plt.plot(val_acc_hist, label="Val Acc")
    plt.legend()
    plt.title("Accuracy")
    plt.show()

    plt.figure()
    plt.plot(train_loss_hist, label="Train Loss")
    plt.plot(val_loss_hist, label="Val Loss")
    plt.legend()
    plt.title("Loss")
    plt.show()

    # =========================
    # CONFUSION MATRIX
    # =========================
    all_preds, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)

            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)
            preds = (probs[:,1] > 0.6).long()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    ConfusionMatrixDisplay(cm, display_labels=["Non-Skin","Skin"]).plot(cmap="Blues")
    plt.show()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()