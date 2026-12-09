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
    test_loader = DataLoader(test_loader, batch_size=BATCH_SIZE)

    print(f"\nDevice: {DEVICE}")
    print(f"Train: {len(train_subset)} | Val: {len(val_subset)} | Test: {len(test_loader)}\n")

    model = ArabicDigit().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:          # احفظ أحسن موديل حسب الـ validation
            best_val_acc = va_acc
            torch.save(model.state_dict(), MODEL_PATH)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}")

    train_time = time.time() - start

    # التقييم النهائي على الـ test بأحسن موديل
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    test_loss, test_acc = run_epoch(model, test_loader, criterion)
    print(f"\nTraining time: {train_time:.1f} sec")
    print(f"TEST  loss {test_loss:.4f} | acc {test_acc:.4f}")

    history["train_time_sec"] = train_time
    history["test_loss"] = test_loss
    history["test_acc"] = test_acc
    with open("custom_cnn_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Saved:", MODEL_PATH, "and custom_cnn_history.json")
