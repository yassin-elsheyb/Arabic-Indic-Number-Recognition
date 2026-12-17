import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import models

from pross_data import train_dataset, test_dataset
from train import ArabicDigit, DEVICE

EPOCHS = 15
BATCH_SIZE = 32
LR = 1e-4
VAL_FRACTION = 0.10
MODEL_PATH = "transfer_learning.pt"
HISTORY_PATH = "transfer_learning_history.json"

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def preprocess_for_resnet(x):
    # x: (B, 1, 28, 28) in [0, 1] on DEVICE -> (B, 3, 224, 224) ImageNet normalized
    x = x.repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def build_resnet18(num_classes=10):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            x_in = preprocess_for_resnet(x)
            out = model(x_in)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def measure_inference_ms(model, loader, is_resnet=False):
    model.eval()
    # Warmup
    xb, _ = next(iter(loader))
    xb = xb.to(DEVICE)
    _ = model(preprocess_for_resnet(xb) if is_resnet else xb)
    if DEVICE == "cuda":
        torch.cuda.synchronize()

    total_imgs = 0
    start = time.time()
    for xb, _ in loader:
        xb = xb.to(DEVICE)
        _ = model(preprocess_for_resnet(xb) if is_resnet else xb)
        total_imgs += xb.size(0)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.time() - start) * 1000.0
    return elapsed_ms / total_imgs


if __name__ == "__main__":
    n_val = int(len(train_dataset) * VAL_FRACTION)
    train_subset, val_subset = random_split(
        train_dataset,
        [len(train_dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"\nDevice: {DEVICE}")
    print(f"Train: {len(train_subset)} | Val: {len(val_subset)} | Test: {len(test_dataset)}")

    model = build_resnet18(num_classes=10)
    xb_sample, _ = next(iter(train_loader))
    xb_sample = xb_sample.to(DEVICE)
    x_res = preprocess_for_resnet(xb_sample)
    out_sample = model(x_res)
    print(f"Shape check -> raw: {tuple(xb_sample.shape)}, resnet_in: {tuple(x_res.shape)}, out: {tuple(out_sample.shape)}\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_sec": []}
    best_val_acc = 0.0
    best_epoch = 0
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        ep_time = time.time() - ep_start

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["epoch_time_sec"].append(ep_time)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_PATH)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"{ep_time:.1f}s")

    train_time = time.time() - start

    # Final evaluation on filtered test set
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    test_loss, test_acc = run_epoch(model, test_loader, criterion)
    print(f"\nTraining time: {train_time:.1f} sec | Best epoch: {best_epoch} (val acc {best_val_acc:.4f})")
    print(f"TEST  loss {test_loss:.4f} | acc {test_acc:.4f}")

    model.eval()
    cm = torch.zeros(10, 10, dtype=torch.long)
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = model(preprocess_for_resnet(xb.to(DEVICE))).argmax(1).cpu()
            for t, p in zip(yb, preds):
                cm[t, p] += 1
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm.numpy())
    print("\nPer-class Accuracy:")
    for c in range(10):
        total_c = cm[c].sum().item()
        acc_c = cm[c, c].item() / total_c if total_c > 0 else 0.0
        print(f"  Digit {c}: {acc_c:.4f} ({cm[c, c].item()}/{total_c})")

    resnet_inf_ms = measure_inference_ms(model, test_loader, is_resnet=True)
    custom_model = ArabicDigit().to(DEVICE)
    custom_model.load_state_dict(torch.load("custom_cnn.pt", map_location=DEVICE, weights_only=True))
    custom_inf_ms = measure_inference_ms(custom_model, test_loader, is_resnet=False)

    print(f"\nInference time/image -> Custom CNN: {custom_inf_ms:.4f} ms | ResNet18: {resnet_inf_ms:.4f} ms")
    print(f"Model size -> custom_cnn.pt: {os.path.getsize('custom_cnn.pt')/1e6:.2f} MB | {MODEL_PATH}: {os.path.getsize(MODEL_PATH)/1e6:.2f} MB")

    history["best_epoch"] = best_epoch
    history["best_val_acc"] = best_val_acc
    history["train_time_sec"] = train_time
    history["test_loss"] = test_loss
    history["test_acc"] = test_acc
    history["confusion_matrix"] = cm.tolist()
    history["inference_ms_per_image"] = resnet_inf_ms
    history["custom_cnn_inference_ms_per_image"] = custom_inf_ms
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print("Saved:", MODEL_PATH, "and", HISTORY_PATH)
