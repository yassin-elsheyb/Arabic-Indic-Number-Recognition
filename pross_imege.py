
import cv2
import os
import numpy as np

IMG_PATH = r"cup_py_phone\WhatsApp Image 2026-12-02 at 5.07.44 PM.jpeg"
OUT_DIR = "custom_dataset"
SIZE = 28

image = cv2.imread(IMG_PATH)

if image is None:
    raise SystemExit("Image is not found")

# --- Processing ---
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

_, thresh = cv2.threshold(
    blur, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

thresh = cv2.dilate(
    thresh, np.ones((3, 3), np.uint8), iterations=1
)

# --- Find Digits ---
contours, _ = cv2.findContours(
    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

boxes = [cv2.boundingRect(c) for c in contours]
boxes = [b for b in boxes if b[2] * b[3] > 80]

print("Number of detected digits:", len(boxes))

if len(boxes) != 10:
    raise SystemExit("Expected 10 digits. Adjust threshold or filter.")

# --- Sort: Two rows, Right to Left ---
boxes.sort(key=lambda b: b[1] + b[3] / 2)

rows = [boxes[:5], boxes[5:]]
ordered = []

for row in rows:
    row.sort(key=lambda b: -(b[0] + b[2] / 2))
    ordered += row

# --- Save Digits ---
for label, (x, y, w, h) in enumerate(ordered):

    digit = thresh[y:y + h, x:x + w]

    # Make square with padding
    s = max(w, h) + 20
    canvas = np.zeros((s, s), dtype=np.uint8)

    canvas[
        (s-h)//2:(s-h)//2+h,
        (s-w)//2:(s-w)//2+w
    ] = digit

    # Resize to 28x28
    canvas = cv2.resize(
        canvas, (SIZE, SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Save in label folder
    folder = os.path.join(OUT_DIR, str(label))
    os.makedirs(folder, exist_ok=True)

    n = len(os.listdir(folder))
    filename = os.path.join(folder, f"{label}_{n}.png")

    cv2.imwrite(filename, canvas)

    # Print individual digit dimensions
    print(f"Digit {label}: {canvas.shape}")

print("\nOriginal Image Shape:", gray.shape)
print("All digits saved in:", OUT_DIR)
