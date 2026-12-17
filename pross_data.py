
import pandas as pd
import numpy as np
import os
import cv2
import torch
from torch.utils.data import TensorDataset, DataLoader, ConcatDataset

# ==================================
# 1. Settings
# ==================================

DATA_DIR = "data_kaggle"
CUSTOM_DIR = "custom_dataset"
DRIVE_DIR = "drive_dataset"
UNSEEN_WRITERS = {"w0"}

BATCH_SIZE = 64

# ==================================
# 2. Load Original Dataset
# ==================================

X_train = pd.read_csv(
    os.path.join(DATA_DIR, "csvTrainImages 60k x 784.csv"),
    header=None
).values

y_train = pd.read_csv(
    os.path.join(DATA_DIR, "csvTrainLabel 60k x 1.csv"),
    header=None
).values.flatten()

X_test = pd.read_csv(
    os.path.join(DATA_DIR, "csvTestImages 10k x 784.csv"),
    header=None
).values

y_test = pd.read_csv(
    os.path.join(DATA_DIR, "csvTestLabel 10k x 1.csv"),
    header=None
).values.flatten()


# ==================================
# 3. Prepare Original Images
# ==================================

# Convert to PyTorch Tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape images: (N, 1, 28, 28) and fix Kaggle H/W orientation
X_train = X_train.reshape(-1, 1, 28, 28).transpose(2, 3)
X_test = X_test.reshape(-1, 1, 28, 28).transpose(2, 3)


# ==================================
# 4. Load Custom Dataset
# ==================================

custom_images = []
custom_labels = []

for label in range(10):

    folder = os.path.join(CUSTOM_DIR, str(label))

    if not os.path.exists(folder):
        continue

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        if image.shape != (28, 28):
            image = cv2.resize(image, (28, 28))

        custom_images.append(image)
        custom_labels.append(label)


# ==================================
# 5. Convert Custom Data to Tensors
# ==================================

if len(custom_images) == 0:
    raise ValueError("No custom images found!")

custom_images = np.array(custom_images)

custom_images = torch.tensor(
    custom_images, dtype=torch.float32
)

custom_labels = torch.tensor(
    custom_labels, dtype=torch.long
)

# Normalize custom images
custom_images = custom_images / 255.0

# Reshape custom images
custom_images = custom_images.unsqueeze(1)


# ==================================
# 6. Load Drive Dataset (Train vs Unseen Test)
# ==================================

drive_train_images, drive_train_labels = [], []
unseen_images, unseen_labels = [], []

if os.path.exists(DRIVE_DIR):
    for label in range(10):
        folder = os.path.join(DRIVE_DIR, str(label))
        if not os.path.exists(folder):
            continue
        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith(".png"):
                continue
            path = os.path.join(folder, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            if image.shape != (28, 28):
                image = cv2.resize(image, (28, 28))
            is_unseen = any(f"_{w}_" in filename for w in UNSEEN_WRITERS)
            if is_unseen:
                unseen_images.append(image)
                unseen_labels.append(label)
            else:
                drive_train_images.append(image)
                drive_train_labels.append(label)

drive_train_images = torch.tensor(np.array(drive_train_images), dtype=torch.float32) / 255.0
drive_train_images = drive_train_images.unsqueeze(1)
drive_train_labels = torch.tensor(drive_train_labels, dtype=torch.long)

unseen_images = torch.tensor(np.array(unseen_images), dtype=torch.float32) / 255.0
unseen_images = unseen_images.unsqueeze(1)
unseen_labels = torch.tensor(unseen_labels, dtype=torch.long)


# ==================================
# 7. Create PyTorch Datasets
# ==================================

original_dataset = TensorDataset(X_train, y_train)

custom_dataset = TensorDataset(
    custom_images, custom_labels
)

drive_train_dataset = TensorDataset(drive_train_images, drive_train_labels)
unseen_handwriting_dataset = TensorDataset(unseen_images, unseen_labels)

# Filter out exact Train-Test duplicates from evaluation dataset
train_hashes = {row.tobytes() for row in X_train.numpy()}
keep_mask = torch.tensor(
    [row.tobytes() not in train_hashes for row in X_test.numpy()],
    dtype=torch.bool
)
X_test_filtered = X_test[keep_mask]
y_test_filtered = y_test[keep_mask]

test_dataset = TensorDataset(X_test_filtered, y_test_filtered)


# ==================================
# 7. Combine Training Datasets
# ==================================

train_dataset = ConcatDataset([
    original_dataset,
    custom_dataset,
    drive_train_dataset,
])


# ==================================
# 8. Create DataLoaders
# ==================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

unseen_loader = DataLoader(
    unseen_handwriting_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==================================
# 9. Print Dataset Information
# ==================================

print("Original Training Images:", len(original_dataset))

print("Custom Training Images:", len(custom_dataset))

print("Drive Training Images:", len(drive_train_dataset))

print("Unseen Handwriting Test Images (w0):", len(unseen_handwriting_dataset))

print("Combined Training Images:", len(train_dataset))

print("Original Testing Images:", len(X_test))

print("Filtered Testing Images:", len(test_dataset))

print("Image Shape:", X_train.shape)

print("Custom Image Shape:", custom_images.shape)

print("Number of Training Batches:", len(train_loader))

print("Number of Testing Batches:", len(test_loader))

print("\nData Preparation Completed Successfully!")
