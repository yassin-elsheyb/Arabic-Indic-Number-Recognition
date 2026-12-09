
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

# Reshape images: (N, 1, 28, 28)
X_train = X_train.reshape(-1, 1, 28, 28)
X_test = X_test.reshape(-1, 1, 28, 28)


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
# 6. Create PyTorch Datasets
# ==================================

original_dataset = TensorDataset(X_train, y_train)

custom_dataset = TensorDataset(
    custom_images, custom_labels
)

test_dataset = TensorDataset(X_test, y_test)


# ==================================
# 7. Combine Training Datasets
# ==================================

train_dataset = ConcatDataset([
    original_dataset,
    custom_dataset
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


# ==================================
# 9. Print Dataset Information
# ==================================

print("Original Training Images:", len(original_dataset))

print("Custom Training Images:", len(custom_dataset))

print("Combined Training Images:", len(train_dataset))

print("Testing Images:", len(test_dataset))

print("Image Shape:", X_train.shape)

print("Custom Image Shape:", custom_images.shape)

print("Number of Training Batches:", len(train_loader))

print("Number of Testing Batches:", len(test_loader))

print("\nData Preparation Completed Successfully!")
