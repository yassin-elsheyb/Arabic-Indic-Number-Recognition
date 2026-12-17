import sys
import cv2
import numpy as np
import torch
from train import ArabicDigit, DEVICE
from train_transfer import build_resnet18, preprocess_for_resnet

CUSTOM_MODEL_PATH = "custom_cnn.pt"
RESNET_MODEL_PATH = "transfer_learning.pt"
IMG_PATH = r"cup_py_phone\WhatsApp Image 2026-12-02 at 5.07.44 PM.jpeg"
SIZE = 28
PAD = 20
MIN_AREA = 80
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"


# ---------- 1. preprocessing ----------
def preprocess(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # If background was already dark (more white pixels than black after BINARY_INV), invert
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)
    thresh = cv2.dilate(thresh, np.ones((3, 3), np.uint8), iterations=1)
    return thresh


def _split_wide_box(thresh, box):
    """Split a wide bounding box that may contain touching digits using vertical projection."""
    x, y, w, h = box
    if w <= 1.5 * h:
        return [box]
    roi = thresh[y:y + h, x:x + w]
    col_sum = np.sum(roi > 0, axis=0)
    # Search for minimum ink valley in the middle 50% of the box
    margin = max(2, w // 4)
    if margin >= w - margin:
        return [box]
    mid_region = col_sum[margin:w - margin]
    split_rel = int(np.argmin(mid_region)) + margin
    # Only split if there's a clear valley (<= 35% of max column ink)
    if col_sum[split_rel] <= 0.35 * max(1, int(np.max(col_sum))):
        left = (x, y, split_rel, h)
        right = (x + split_rel, y, w - split_rel, h)
        res = []
        if left[2] * left[3] > MIN_AREA:
            res.extend(_split_wide_box(thresh, left))
        if right[2] * right[3] > MIN_AREA:
            res.extend(_split_wide_box(thresh, right))
        return res if res else [box]
    return [box]


# ---------- 2. find + sort digits (left -> right) ----------
def find_boxes(thresh):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes = [cv2.boundingRect(c) for c in contours]
    raw_boxes = [b for b in raw_boxes if b[2] * b[3] > MIN_AREA and b[3] >= 8 and b[2] >= 3]
    boxes = []
    for b in raw_boxes:
        boxes.extend(_split_wide_box(thresh, b))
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
def load_model(model_type="custom_cnn", path=None):
    if model_type == "resnet18":
        ckpt = path or RESNET_MODEL_PATH
        model = build_resnet18(num_classes=10)
    else:
        ckpt = path or CUSTOM_MODEL_PATH
        model = ArabicDigit().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def predict_crops(model, crops, model_type="custom_cnn"):
    x = torch.from_numpy(np.stack(crops)).float().div(255.0).unsqueeze(1).to(DEVICE)
    if model_type == "resnet18":
        x = preprocess_for_resnet(x)
    probs = torch.softmax(model(x), dim=1)
    conf, pred = probs.max(dim=1)
    return pred.tolist(), conf.tolist()


# ---------- 5. full pipeline ----------
def read_number(image, model, model_type="custom_cnn", return_debug=False):
    thresh = preprocess(image)
    boxes = find_boxes(thresh)
    if not boxes:
        if return_debug:
            return "", [], [], boxes, [], thresh
        return "", [], [], boxes, []
    crops = [crop_digit(thresh, b) for b in boxes]
    preds, confs = predict_crops(model, crops, model_type=model_type)
    number = "".join(str(p) for p in preds)
    if return_debug:
        return number, preds, confs, boxes, crops, thresh
    return number, preds, confs, boxes, crops


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else IMG_PATH
    model_type = sys.argv[2] if len(sys.argv) > 2 else "custom_cnn"

    image = cv2.imread(img_path)
    if image is None:
        raise SystemExit(f"Image is not found: {img_path}")

    model = load_model(model_type=model_type)
    number, preds, confs, boxes, crops = read_number(image, model, model_type=model_type)

    print(f"Model: {model_type} | Device: {DEVICE}")
    print("Detected digits:", len(boxes))
    for i, (p, c) in enumerate(zip(preds, confs)):
        print(f"  digit {i + 1}: {p} ({ARABIC_DIGITS[p]})  confidence {c:.2%}")
    print("\nPredicted number:", number)
    print("In Arabic-Indic :", "".join(ARABIC_DIGITS[p] for p in preds))

    vis = image.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 3)
        cv2.putText(vis, f"{i + 1}:{preds[i]}", (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.imwrite("debug_boxes.jpg", vis)
    if crops:
        cv2.imwrite("debug_crops.png", np.hstack(crops))
    print("Saved debug_boxes.jpg and debug_crops.png")
