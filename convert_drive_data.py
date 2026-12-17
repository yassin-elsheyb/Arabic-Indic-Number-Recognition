#!/usr/bin/env python3
"""
convert_drive_data.py
=====================
Converts the shared Drive folder ("Vision datasets Zero to Nine/my-images/0..9")
into the same format the models were trained on:

    28x28, 1 channel (uint8), WHITE digit on BLACK background, upright.

It does NOT touch the source folder and does NOT touch custom_dataset/.
Everything is written to a separate output folder:

    <out>/<digit>/digit_<d>_<writer>_<NN>.png   converted 28x28 images
    <out>/manifest.csv                          one row per source image
    <out>/review/class_<d>.png                  contact sheet per digit (look at these!)

Usage (Windows PowerShell, inside the project venv):
    python convert_drive_data.py --src "C:\\path\\to\\my-images" --out drive_dataset

File naming convention understood (writer id = who wrote it):
    digit_<d>_<NN>.png                 -> writer "w0"   (no id in the name)
    digit_<d>_<writerid>_<NN>.png      -> writer "<writerid>"
Anything else is still converted, with writer "unknown".

Only needs: numpy, opencv-python (already in the project venv).
"""
import argparse
import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
SIZE = 28            # final image size (same as Kaggle / custom_dataset)
FILL = 0.75          # digit's longest side = 75% of the canvas
                     #   (custom_dataset ~0.76, Kaggle ~0.66 -> in between)
WORK_LONG = 160      # every crop is first scaled so its long side = 160 px,
                     #   so blur / threshold / dilation behave the same on a
                     #   22x23 crop and on a 600x400 photo crop
BORDER = 10          # replicate-padding added before thresholding
DILATE = 3           # 3x3 dilation, same as pross_imege.py (0 disables)
MIN_COMP_ABS = 12    # smaller blobs (px at WORK_LONG scale) are noise ...
MIN_COMP_REL = 0.02  # ... and so are blobs < 2% of the biggest blob
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
NAME_RE = re.compile(r"^digit_(\d)_(?:([A-Za-z0-9\-]+)_)?(\d+)$")
PALETTE = [(219, 152, 52), (113, 204, 46), (15, 196, 241), (182, 89, 155),
           (156, 188, 26), (199, 195, 189), (230, 160, 200), (120, 200, 255)]  # no red


# ---------------------------------------------------------------- I/O helpers
def imread_gray(path):
    """Unicode-safe read (cv2.imread fails on non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:  # composite transparent PNGs on white
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def imwrite_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))


# ---------------------------------------------------------------- conversion
def convert(gray, size=SIZE, fill=FILL, dilate=DILATE):
    """gray: 2-D uint8 crop of ONE digit (any size, any polarity).
    Returns (28x28 uint8 white-on-black, flags list) or (None, flags)."""
    flags = []
    h, w = gray.shape
    scale = WORK_LONG / float(max(h, w))
    g = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))),
                   interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    hs, ws = g.shape
    g = cv2.copyMakeBorder(g, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_REPLICATE)

    # flat-field correction: divide by a heavy median blur (= the uneven
    # paper/lighting, strokes are too thin to survive it) so that shadows and
    # gradients do not confuse Otsu. Paper becomes ~128, ink goes away from it.
    bg = cv2.medianBlur(g, (WORK_LONG // 2) | 1)
    g = np.clip(g.astype(np.float32) / (bg.astype(np.float32) + 1.0) * 128.0,
                0, 255).astype(np.uint8)

    blur = cv2.GaussianBlur(g, (5, 5), 0)
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ink = the minority class (digit strokes cover less area than paper)
    ink = cv2.bitwise_not(bright) if (bright > 0).mean() > 0.5 else bright

    frac = (ink > 0).mean()
    if frac < 0.01:
        flags.append("low_ink")
    elif frac > 0.45:
        flags.append("high_ink")
    if ink.any() and (~(ink > 0)).any():
        if abs(float(blur[ink > 0].mean()) - float(blur[ink == 0].mean())) < 25:
            flags.append("low_contrast")

    if dilate and dilate > 1:
        ink = cv2.dilate(ink, np.ones((dilate, dilate), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None, flags + ["no_ink"]
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = int(areas.max())
    keep = [i + 1 for i, a in enumerate(areas)
            if a >= max(MIN_COMP_ABS, MIN_COMP_REL * big)]
    if sum(a >= 0.15 * big for a in areas[[k - 1 for k in keep]]) >= 2:
        flags.append("multi_part")      # legit for some digits, but worth a look

    mask = (np.isin(lab, keep) * 255).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    # ink touching the original crop's outer edge -> digit may be cut off
    if (x0 <= BORDER + 1 or y0 <= BORDER + 1 or
            x1 >= BORDER + ws - 2 or y1 >= BORDER + hs - 2):
        flags.append("edge_ink")

    crop = mask[y0:y1 + 1, x0:x1 + 1]
    ch, cw = crop.shape
    s = int(np.ceil(max(ch, cw) / fill))
    canvas = np.zeros((s, s), np.uint8)
    oy, ox = (s - ch) // 2, (s - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA), flags


def parse_name(stem):
    m = NAME_RE.match(stem)
    if not m:
        return None, "unknown", None
    d, writer, nn = m.groups()
    return int(d), writer or "w0", nn


# ---------------------------------------------------------------- review sheet
def review_sheet(items, per_row=12, scale=3):
    """items: list of dicts(img, writer, name, flagged). Returns a BGR montage."""
    writers = sorted({it["writer"] for it in items})
    color = {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(writers)}
    tile = SIZE * scale + 12
    rows = (len(items) + per_row - 1) // per_row
    sheet = np.full((rows * (tile + 14) + 18, per_row * tile, 3), 30, np.uint8)
    for i, it in enumerate(items):
        r, c = divmod(i, per_row)
        big = cv2.resize(it["img"], (SIZE * scale,) * 2, interpolation=cv2.INTER_NEAREST)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        col = (0, 0, 255) if it["flagged"] else color[it["writer"]]
        big = cv2.copyMakeBorder(big, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=col)
        if it["flagged"]:   # make the red border thicker than the writer borders
            cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), col, 3)
        y, x = r * (tile + 14), c * tile
        sheet[y:y + big.shape[0], x:x + big.shape[1]] = big
        cv2.putText(sheet, it["name"], (x + 2, y + big.shape[0] + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 220, 220), 1, cv2.LINE_AA)
    x = 4
    ly = sheet.shape[0] - 5
    cv2.putText(sheet, "writers:", (x, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                (200, 200, 200), 1, cv2.LINE_AA)
    x += 52
    for w in writers:
        cv2.rectangle(sheet, (x, ly - 9), (x + 10, ly + 1), color[w], -1)
        cv2.putText(sheet, w[:12], (x + 14, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (200, 200, 200), 1, cv2.LINE_AA)
        x += 22 + 7 * min(len(w), 12)
    cv2.rectangle(sheet, (x, ly - 9), (x + 10, ly + 1), (0, 0, 255), -1)
    cv2.putText(sheet, "needs review (see flags in manifest.csv)", (x + 14, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1, cv2.LINE_AA)
    return sheet


# ---------------------------------------------------------------- main
def find_class_dirs(src):
    found = defaultdict(list)
    for d in range(10):
        for p in sorted(src.rglob(str(d))):
            if p.is_dir() and any(f.suffix.lower() in EXTS for f in p.iterdir()):
                found[d].append(p)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder that contains sub-folders 0..9")
    ap.add_argument("--out", default="drive_dataset", help="output folder (default: drive_dataset)")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--fill", type=float, default=FILL)
    ap.add_argument("--dilate", type=int, default=DILATE)
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="also save images identical to an earlier one (default: skip them)")
    ap.add_argument("--no-review", action="store_true", help="do not write review sheets")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if not src.is_dir():
        sys.exit(f"--src is not a folder: {src}")
    class_dirs = find_class_dirs(src)
    if not class_dirs:
        sys.exit(f"No sub-folders named 0..9 with images found under {src}")
    out.mkdir(parents=True, exist_ok=True)

    rows, seen, per_class = [], {}, defaultdict(list)
    for d in range(10):
        files = sorted(f for cd in class_dirs.get(d, []) for f in cd.iterdir()
                       if f.suffix.lower() in EXTS)
        for f in files:
            fd, writer, nn = parse_name(f.stem)
            row = dict(label=d, writer=writer, source=str(f.relative_to(src)),
                       out="", src_w="", src_h="", flags="", duplicate_of="")
            gray = imread_gray(f)
            if gray is None:
                row["flags"] = "unreadable"
                rows.append(row)
                continue
            row["src_h"], row["src_w"] = gray.shape
            img, flags = convert(gray, a.size, a.fill, a.dilate)
            if fd is not None and fd != d:
                flags.append(f"label_mismatch(file={fd},folder={d})")
            if img is None:
                row["flags"] = ";".join(flags)
                rows.append(row)
                continue
            digest = hashlib.md5(img.tobytes()).hexdigest()
            if digest in seen:
                row["duplicate_of"] = seen[digest]
                flags.append("duplicate")
                if not a.keep_duplicates:
                    row["flags"] = ";".join(flags)
                    rows.append(row)
                    continue
            name = f"digit_{d}_{writer}_{nn if nn else f.stem}.png"
            (out / str(d)).mkdir(exist_ok=True)
            imwrite_png(out / str(d) / name, img)
            seen.setdefault(digest, f"{d}/{name}")
            row["out"] = f"{d}/{name}"
            row["flags"] = ";".join(flags)
            rows.append(row)
            review_flags = [x for x in flags if x not in ("duplicate",)]
            per_class[d].append(dict(img=img, writer=writer, name=f"{writer[:4]}{nn or ''}",
                                     flagged=bool(review_flags)))

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    if not a.no_review:
        (out / "review").mkdir(exist_ok=True)
        for d, items in per_class.items():
            imwrite_png(out / "review" / f"class_{d}.png", review_sheet(items))

    # ------------------------------------------------------------ summary
    saved = [r for r in rows if r["out"]]
    writers = sorted({r["writer"] for r in rows})
    print(f"\nsource images : {len(rows)}   saved: {len(saved)}   "
          f"skipped: {len(rows) - len(saved)}")
    print("\nsaved images per digit x writer")
    print("digit  " + "  ".join(f"{w[:12]:>12}" for w in writers) + "   total")
    for d in range(10):
        cnt = Counter(r["writer"] for r in saved if r["label"] == d)
        print(f"{d:>5}  " + "  ".join(f"{cnt.get(w, 0):>12}" for w in writers)
              + f"   {sum(cnt.values()):>5}")
    flag_count = Counter(x.split("(")[0] for r in rows for x in r["flags"].split(";") if x)
    print("\nflags:", dict(flag_count) if flag_count else "none")
    print(f"output : {out.resolve()}")
    print("NEXT   : open <out>/review/class_*.png and check every digit by eye "
          "(red border = flagged).")


if __name__ == "__main__":
    main()
