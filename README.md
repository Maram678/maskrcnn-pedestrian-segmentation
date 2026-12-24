# Pedestrian Instance Segmentation with Mask R-CNN

Fine-tunes torchvision's Mask R-CNN (ResNet-50 FPN) to find each pedestrian in a street photo and outline it with a box and a pixel mask, using the Penn-Fudan dataset. It includes training with validation, COCO-style box and mask mAP evaluation on a held-out test split, and a script that draws the predictions on an image.

## Problem

Object detection says where a person is with a rectangle. Instance segmentation goes one step further and says which pixels belong to which person, even when people overlap. This project trains a model for that task on a small public dataset, with one class: pedestrian.

## Where it is useful

- As a worked example of fine-tuning Mask R-CNN on a small dataset whose labels are instance-id masks (0 for background, 1, 2, ... for each object). Pointing the dataset class at another folder with the same layout is enough to reuse it.
- As a starting point for tasks that need per-person masks in street scenes, such as counting people or measuring how much of a pavement is occupied. It is a learning project and has not been tested outside Penn-Fudan.

## Key features

- Dataset class that turns Penn-Fudan instance masks into per-person boxes, labels and binary masks, pairs image and mask files by name, and drops instances whose box has no area.
- Seeded train / validation / test split, saved to `split.json` so evaluation uses exactly the held-out files.
- Horizontal-flip augmentation for the training split only, flipping the image, masks and boxes together.
- Box and mask mAP on the validation split after every epoch; the epoch with the best validation mask mAP is kept as `best.pt`.
- `evaluate.py` reports mAP, mAP@0.50 and mAP@0.75 for boxes and for masks on the test split.
- `predict.py` writes a copy of an image with the predicted masks, boxes and scores drawn on it.
- Tests that run on CPU in about a minute with synthetic images, without downloading data or weights.

## How it works

```mermaid
flowchart LR
    A[Image] --> B[ResNet-50 + FPN<br/>feature maps]
    B --> C[Region proposal<br/>network]
    B --> D[RoI heads]
    C --> D
    D --> E[Class and box<br/>per region]
    D --> F[Mask<br/>per detected box]
```

The model is `torchvision.models.detection.maskrcnn_resnet50_fpn`. Its box predictor and mask predictor are replaced with new ones for two classes (background and pedestrian); everything else is kept. In training mode the model returns five losses (classification, box regression, mask, RPN objectness, RPN box regression), which are summed and minimised with SGD.

| Setting | Value |
|---|---|
| Model | Mask R-CNN, ResNet-50 FPN backbone |
| Starting weights | COCO-trained Mask R-CNN (`weights: DEFAULT`); configurable, see below |
| New heads | `FastRCNNPredictor` (2 classes), `MaskRCNNPredictor` (hidden layer 256, 2 classes) |
| Optimiser | SGD, learning rate 0.005, momentum 0.9, weight decay 0.0005 |
| Learning-rate schedule | StepLR, multiplied by 0.1 every 8 epochs (at epochs 8 and 16 of 20) |
| Batch size / epochs | 2 / 20 |
| Augmentation (training only) | Horizontal flip with probability 0.5 |
| Split | 70% train, 15% validation, 15% test, seed 42 |
| Checkpoint selection | Best validation mask mAP |
| Metric | COCO-style mAP for boxes and masks (`torchmetrics`), mask threshold 0.5 |

All of these are in [`configs/default.yaml`](configs/default.yaml).

### Credit

The approach follows the official *TorchVision Object Detection Finetuning Tutorial* from the PyTorch tutorials: the same dataset, the same way of reading instance masks, the same head replacement with a hidden layer of 256, and the same SGD settings and batch size. The StepLR schedule, the horizontal flip and the COCO starting weights in this repository also come from that tutorial.

What the original notebook did differently from the tutorial, and what this repository keeps:

- It does not use the tutorial's helper scripts (`engine.py`, `utils.py`, `coco_eval.py`). The training loop is written out directly.
- Evaluation uses `torchmetrics` `MeanAveragePrecision` for boxes and masks instead of the tutorial's COCO evaluator.
- It visualises ground-truth and predicted instances with its own plotting code.

## Dataset

Penn-Fudan Database for Pedestrian Detection and Segmentation, collected at the University of Pennsylvania and Fudan University (Wang, Shi, Song and Shen, "Object Detection Combining Recognition and Segmentation", ACCV 2007). The dataset's own readme describes 170 images with 345 labelled pedestrians. The original run log does not print the dataset size, so that figure comes from the dataset documentation, not from the run. With 170 images the default split gives 120 / 25 / 25.

The original notebook read the Kaggle copy `psvishnu/pennfudan-database-for-pedestrian-detection-zip`. The data is not included here. Download it from the dataset's home page or from Kaggle, check its licence terms before use, and unpack it as:

```
data/PennFudanPed/
├── PNGImages/    FudanPed00001.png, ...
└── PedMasks/     FudanPed00001_mask.png, ...
```

Each mask is a single-channel PNG with 0 for background and a different integer for each pedestrian. Other folders in the archive are not used.

## Results

**The code in this repository, with its default settings, has not been run on the real dataset, so it has no results yet.** Running the training and evaluation commands below writes them to `outputs/history.json` and `outputs/test_metrics.json`.

The only recorded numbers come from the log of the original Kaggle notebook run, and they belong to a different setup:

- The model was created with `maskrcnn_resnet50_fpn()` and no weights argument. The log shows only the ImageNet ResNet-50 file (`resnet50-0676ba61.pth`) being downloaded, so the backbone was pretrained and the feature pyramid, region proposal network and all heads started from random values.
- 20 epochs at a constant learning rate, no augmentation, no validation during training; the model after the last epoch was evaluated.
- The evaluation set was the 20% part of a seeded 80/20 split (34 images if the dataset has its documented 170). It was not used during training, but it is the only held-out set, and it is small.

| Original run, 20% hold-out | Boxes | Masks |
|---|---|---|
| mAP (IoU 0.50:0.95) | 0.5405 | 0.5560 |
| mAP at IoU 0.50 | 0.9180 | 0.9047 |
| mAP at IoU 0.75 | 0.5440 | 0.6451 |
| Mean average recall, 100 detections | 0.6192 | 0.6014 |

The training loss (sum of the five losses, averaged over batches) went from 1.2023 in epoch 1 to 0.2476 in epoch 20, with some bumps on the way (0.3190 in epoch 12, 0.3727 in epoch 13).

To train the same setup with this code, set `model.weights: null`, `data.hflip_prob: 0` and `training.lr_gamma: 1.0` in the config. The split would still be the three-way split and the best validation epoch would be kept, so the numbers would not be directly comparable with the table.

## Getting started

Requires Python 3.10 or later. A GPU is strongly recommended for training; Mask R-CNN is slow on CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # add ",notebook" for Jupyter and matplotlib
```

```bash
# Train (settings are in configs/default.yaml). The first run downloads the COCO weights.
python -m pedestrian_maskrcnn.train --config configs/default.yaml

# Box and mask mAP of the best checkpoint on the test split
python -m pedestrian_maskrcnn.evaluate --checkpoint outputs/best.pt

# Draw the predicted masks and boxes on one image
python -m pedestrian_maskrcnn.predict street.png --checkpoint outputs/best.pt --output outputs/prediction.png

# Run the tests (synthetic images, no downloads)
pytest
```

Training writes `outputs/split.json` (the file names in each split), `outputs/best.pt` and `outputs/history.json` (loss, learning rate and validation mAP per epoch). `evaluate` reads `split.json` from the checkpoint's folder. Loading a checkpoint does not download anything.

The tests train one tiny epoch of the full-size network, which writes a checkpoint of about 170 MB to the temporary folder and deletes it afterwards.

## Project structure

```
maskrcnn-pedestrian-segmentation/
├── README.md
├── pyproject.toml
├── configs/default.yaml               # every path and hyperparameter
├── src/pedestrian_maskrcnn/
│   ├── data.py                        # dataset, split, horizontal flip, loaders
│   ├── model.py                       # Mask R-CNN with replaced heads
│   ├── train.py                       # training loop, validation, best checkpoint
│   ├── evaluate.py                    # box and mask mAP
│   ├── predict.py                     # inference on one image and drawing
│   └── utils.py                       # config, seeding, checkpoints
├── tests/test_pipeline.py
└── notebooks/mask_rcnn_segmentation.ipynb   # cleaned copy of the original notebook
```

## Changes from the original notebook

Kept: the model, the head replacement, SGD with the same learning rate, momentum and weight decay, batch size 2, 20 epochs, the seed, the `torchmetrics` mAP evaluation and the 0.5 mask threshold.

Changed, with the reason:

| Change | Reason |
|---|---|
| Starting weights are a config option and default to the COCO-trained Mask R-CNN. | The notebook called `maskrcnn_resnet50_fpn()` with no arguments, which on current torchvision loads only an ImageNet backbone. The tutorial it follows starts from the COCO detector, and training the detection layers from random values on roughly 136 images is a much harder problem than the one intended. The original behaviour is still available with `weights: null`. |
| Train / validation / test split (70 / 15 / 15) instead of train / validation (80 / 20), saved to `split.json`. | The original had one held-out set. Once a validation set is used to pick the best epoch, a separate test set is needed for an honest final number. |
| Validation mAP after every epoch, and the best epoch is saved as a checkpoint. | The original did not validate during training and did not save the model, so nothing could be evaluated or reused after the notebook session ended. |
| StepLR schedule (factor 0.1 every 8 epochs). | The original used a constant learning rate. The tutorial decays every 3 epochs, but it trains for only a few epochs; with the 20 epochs kept from the notebook that step would shrink the learning rate to almost nothing by epoch 10, so the step is 8. |
| Horizontal flip for the training split. | The original had no augmentation, and the dataset is very small. The flip is the tutorial's augmentation. |
| The dataset class takes the dataset folder as an argument and pairs each image with `<name>_mask.png`. | The original read two global path variables and paired two separately sorted file lists by position, which silently mismatches if a file is missing. |
| Instances whose box has zero width or height are dropped. | torchvision raises an error for such boxes during training. |
| The batch loop no longer reuses the name `images`. | In the notebook the loop variable overwrote the global list of image file names, so cells could not be re-run after training. |
| Final evaluation runs on the test split and reports six named values instead of printing the whole metric dictionary. | Same metric, measured on data that played no part in training or model selection. |
| Training stops with an error if the loss becomes infinite or NaN. | Otherwise a diverged run continues silently. |
| `predict.py` draws with torchvision's drawing utilities and saves a file. | The notebook drew with matplotlib inline; a script needs a file output. The cleaned notebook still uses matplotlib. |
| The `pip install torchmetrics` cell is gone. | It is a declared dependency in `pyproject.toml`. |

## Limitations

- **Not re-run.** The corrected pipeline has only been exercised by the tests on synthetic images. Its accuracy on Penn-Fudan is not known yet.
- **Very small dataset.** With about 25 test images, mAP will move noticeably with the seed. A single split is not a reliable estimate; cross-validation would be better.
- **The COCO weights already know people.** COCO has a person class, so with the default weights the result measures how well an existing person detector adapts to this dataset, not how well the model learns pedestrians from scratch.
- **Schedule not tuned.** The step size of 8 epochs was chosen by reasoning about the 20-epoch budget, not by experiment; `lr_step_size`, `lr_gamma` and `epochs` are worth tuning together.
- **One class, one kind of scene.** The images are street and campus scenes with upright, mostly unoccluded pedestrians.
- **Not deterministic.** Seeds are set, but GPU runs of Mask R-CNN can still differ slightly from one run to the next.

## Next steps

- Run the default configuration and record validation and test mAP here.
- Compare three starting points on the same split: COCO weights, ImageNet backbone only, and the COCO model's own person class without fine-tuning.
- Use k-fold cross-validation to put an error bar on the test mAP.
- Tune the schedule and number of epochs together, and try the other augmentations (scale jitter, photometric changes).

## Source

Refactored from my Kaggle notebook, [Mask_RCNN_Segmentation](https://www.kaggle.com/code/maramkhalid67/mask-rcnn-segmentation). A cleaned copy is in [`notebooks/mask_rcnn_segmentation.ipynb`](notebooks/mask_rcnn_segmentation.ipynb).

## Licence

Released under the [MIT License](LICENSE).
