# Arabic-Indic Handwritten Number Recognition

Reads a handwritten **multi-digit** number written with Arabic-Indic digits (٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩)
from a photo: it cleans the image, splits it into single digits, classifies every digit with a
deep-learning model, and joins the results into the final number.

Two models are trained and compared on the same data and the same pipeline:

| Model | What it is |
|---|---|
| **Custom CNN** | 4-conv-layer CNN trained from scratch (`train.py`) |
| **ResNet18 (transfer learning)** | ImageNet-pretrained ResNet18, last layer replaced by 10 classes, fine-tuned (`train_transfer.py`) |

```
image -> grayscale + blur + Otsu threshold -> contours -> bounding boxes sorted left->right
      -> crop / pad / resize each digit to 28x28 -> CNN or ResNet18 -> digits joined into the number
```

## Results

Test set = Kaggle test images (10,000) minus the 13 that are exact duplicates of training images
-> **9,987 images**. Numbers are copied from `custom_cnn_history.json` and
`transfer_learning_history.json` (RTX 4050 Laptop GPU).

| | Custom CNN | ResNet18 |
|---|---|---|
| Best validation accuracy | 99.68 % (epoch 13) | 99.80 % (epoch 10) |
| Test accuracy | 99.31 % | 99.37 % |
| Test loss | 0.0326 | 0.0245 |
| Training time | 107 s (20 epochs) | 2,210 s (15 epochs) |
| Model file size | 1.89 MB | ~44.8 MB |
| Inference time / image | 0.050 ms | 0.712 ms |

| Unseen writer `w0` accuracy (100 images) | 96.00 % (96/100) | 98.00 % (98/100) |
| Unseen writer `w0` loss | 0.1317 | 0.0634 |

## Data

* **Kaggle Arabic Handwritten Digits Dataset (AHDD)** - 60,000 train / 10,000 test images, 28x28,
  stored as CSV ([Kaggle AHDD](https://www.kaggle.com/datasets/mloey1/ahdd1)).
  The CSV images are stored transposed; `pross_data.py` fixes the orientation.
* **`custom_dataset/`** - digits cropped from our own phone photo (`pross_imege.py`).
* **`drive_dataset/`** - 330 digits (33 per class) written by 3 contributors, converted to the same
  format by `convert_drive_data.py` (`manifest.csv` lists the contributor and flags of every image,
  `review/` holds one contact sheet per digit). Writer `w0` is **never used for training**; it is the
  "unseen handwriting" set.
* Every image the models see is 28x28, grayscale, white digit on black background, values /255.

## Setup

```bash
git clone https://github.com/yassin-elsheyb/Arabic-Indic-Number-Recognition
cd Arabic-Indic-Number-Recognition
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

The **demo app and `predict_num.py` need nothing else** (the trained weights are in the repo).
Only training / evaluation needs the Kaggle data: download the dataset and put the four CSV files in
`data_kaggle/` with these exact names:

```
csvTrainImages 60k x 784.csv    csvTrainLabel 60k x 1.csv
csvTestImages 10k x 784.csv     csvTestLabel 10k x 1.csv
```

## Usage

| Task | Command |
|---|---|
| Web app (upload image, choose model) | `python gradio_app.py` |
| Read a number from the command line | `python predict_num.py path/to/image.jpg [custom_cnn\|resnet18]` |
| Train the Custom CNN (~2 min on a GPU) | `python main_CNN.py` |
| Train ResNet18 (~37 min on an RTX 4050) | `python train_transfer.py` |
| Convert new contributor images | `python convert_drive_data.py --src <folder with 0..9> --out drive_dataset` |

`predict_num.py` also writes `debug_boxes.jpg` and `debug_crops.png` so you can see what was detected.
`transfer_learning.pt` (ResNet18 weights, ~45 MB) is part of the repository; if it is missing, run
`python train_transfer.py` to create it.

## Files

| File | Purpose |
|---|---|
| `pross_imege.py` | cut the 10 digits of a writing sheet into `custom_dataset/` |
| `convert_drive_data.py` | convert contributor images to the training format |
| `pross_data.py` | load Kaggle + custom + Drive data, build the loaders and the filtered test set |
| `train.py` | Custom CNN (`ArabicDigit`) and the training / evaluation loop |
| `model_utils.py` | ResNet18 builder and preprocessing (no dataset import, safe for inference) |
| `main_CNN.py` / `train_transfer.py` | train, evaluate and save each model + history JSON |
| `predict_num.py` | the multi-digit recognition pipeline |
| `gradio_app.py` | web interface |

## Known limitations

* One line of digits, read left to right.
* Segmentation uses one global threshold, so strong shadows / uneven lighting and small stray marks
  can create extra "digits". Use an evenly lit photo of clean paper.
* ٠ is written as a dot (sometimes a short dash); very small marks next to larger digits can be missed
  or confused with ١.
* The unseen-writer test is small (10 images per digit).

## Credits

* Dataset: Arabic Handwritten Digits Dataset (AHDD), Kaggle (`mloey1/ahdd1`).
* Pretrained weights: torchvision ResNet18 (ImageNet).
* Extra handwriting samples: Collected from project contributors (`custom_dataset/` and `drive_dataset/`).
