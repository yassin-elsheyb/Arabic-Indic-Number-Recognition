import sys
import cv2
import numpy as np
import torch
from train import ArabicDigit, DEVICE

MODEL_PATH = "custom_cnn.pt"
IMG_PATH = r"cup_py_phone\WhatsApp Image 2026-12-02 at 5.07.44 PM.jpeg"
SIZE = 28
PAD = 20
MIN_AREA = 80
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"


# ---------- 1. preprocessing ----------
def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = cv2.dilate(thresh, np.ones((3, 3), np.uint8), iterations=1)
    return thresh


# ---------- 2. find + sort digits (left -> right) ----------
def find_boxes(thresh):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if b[2] * b[3] > MIN_AREA]
    boxes.sort(key=lambda b: b[0] + b[2] / 2)
    return boxes


# ---------- 3. crop one digit ----------
def crop_digit(thresh, box):
    x, y, w, h = box
    digit = thresh[y:y + h, x:x + w]
    s = max(w, h) + PAD
    canvas = np.zeros((s, s), dtype=np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = digit
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


# ---------- 4. model ----------
def load_model(path=MODEL_PATH):
    model = ArabicDigit().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def predict_crops(model, crops):
    # نفس تجهيز الداتا في التدريب: قيم من 0 لـ 1، شكل (N, 1, 28, 28)
    x = torch.from_numpy(np.stack(crops)).float().div(255.0).unsqueeze(1).to(DEVICE)
    probs = torch.softmax(model(x), dim=1)
    conf, pred = probs.max(dim=1)
    return pred.tolist(), conf.tolist()


# ---------- 5. full pipeline ----------
def read_number(image, model):
    thresh = preprocess(image)
    boxes = find_boxes(thresh)
    if not boxes:
        return "", [], [], boxes, []
    crops = [crop_digit(thresh, b) for b in boxes]
    preds, confs = predict_crops(model, crops)
    number = "".join(str(p) for p in preds)
    return number, preds, confs, boxes, crops


if __name__ == "__main__":
    # لو بعت مسار في التيرمنال هيستخدمه، لو لأ هيستخدم IMG_PATH
    img_path = sys.argv[1] if len(sys.argv) > 1 else IMG_PATH

    image = cv2.imread(img_path)
    if image is None:
        raise SystemExit(f"Image is not found: {img_path}")

    model = load_model()
    number, preds, confs, boxes, crops = read_number(image, model)

    print("Detected digits:", len(boxes))
    for i, (p, c) in enumerate(zip(preds, confs)):
        print(f"  digit {i + 1}: {p} ({ARABIC_DIGITS[p]})  confidence {c:.2%}")
    print("\nPredicted number:", number)
    print("In Arabic-Indic :", "".join(ARABIC_DIGITS[p] for p in preds))

    # صور للتأكد بعينك إن الـ segmentation سليم
    vis = image.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 3)
        cv2.putText(vis, f"{i + 1}:{preds[i]}", (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.imwrite("debug_boxes.jpg", vis)
    if crops:
        cv2.imwrite("debug_crops.png", np.hstack(crops))
    print("Saved debug_boxes.jpg and debug_crops.png")