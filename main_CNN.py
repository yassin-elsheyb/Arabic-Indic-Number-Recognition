import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# الداتا (هيطبع معلومات الداتا أول ما يشتغل)
from pross_data import train_dataset, test_loader, BATCH_SIZE
# الموديل ودوال التدريب
from train import ArabicDigit, run_epoch, DEVICE

EPOCHS = 20
LR = 1e-3
VAL_FRACTION = 0.10
MODEL_PATH = "custom_cnn.pt"


if __name__ == "__main__":
    # validation set مقتطع من الـ training
    n_val = int(len(train_dataset) * VAL_FRACTION)
    train_subset, val_subset = random_split(
        train_dataset,
        [len(train_dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE)

    print(f"\nDevice: {DEVICE}")
    print(f"Train: {len(train_subset)} | Val: {len(val_subset)} | Test: {len(test_loader.dataset)}\n")

    model = ArabicDigit().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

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

        if va_acc > best_val_acc:          # احفظ أحسن موديل حسب الـ validation
            best_val_acc = va_acc
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_PATH)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"{ep_time:.1f}s")

    train_time = time.time() - start

    # التقييم النهائي على الـ test بأحسن موديل
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    test_loss, test_acc = run_epoch(model, test_loader, criterion)
    print(f"\nTraining time: {train_time:.1f} sec | Best epoch: {best_epoch} (val acc {best_val_acc:.4f})")
    print(f"TEST  loss {test_loss:.4f} | acc {test_acc:.4f}")

    # Confusion matrix & per-class accuracy on CUDA
    model.eval()
    cm = torch.zeros(10, 10, dtype=torch.long)
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = model(xb.to(DEVICE)).argmax(1).cpu()
            for t, p in zip(yb, preds):
                cm[t, p] += 1
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm.numpy())
    print("\nPer-class Accuracy:")
    for c in range(10):
        total_c = cm[c].sum().item()
        acc_c = cm[c, c].item() / total_c if total_c > 0 else 0.0
        print(f"  Digit {c}: {acc_c:.4f} ({cm[c, c].item()}/{total_c})")

    history["best_epoch"] = best_epoch
    history["best_val_acc"] = best_val_acc
    history["train_time_sec"] = train_time
    history["test_loss"] = test_loss
    history["test_acc"] = test_acc
    history["confusion_matrix"] = cm.tolist()
    with open("custom_cnn_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Saved:", MODEL_PATH, "and custom_cnn_history.json")
