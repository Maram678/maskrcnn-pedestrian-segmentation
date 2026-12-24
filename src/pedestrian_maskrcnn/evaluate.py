"""Box and mask mAP on the held-out test split:
python -m pedestrian_maskrcnn.evaluate --checkpoint outputs/best.pt
"""

import argparse
import json
from pathlib import Path

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from pedestrian_maskrcnn.data import SPLIT_NAMES, build_dataloaders, load_split
from pedestrian_maskrcnn.utils import get_device, load_checkpoint

# Our name -> torchmetrics name. mAP averages over IoU 0.50:0.95 (COCO convention).
REPORTED_METRICS = {
    "box_map": "bbox_map",
    "box_map_50": "bbox_map_50",
    "box_map_75": "bbox_map_75",
    "mask_map": "segm_map",
    "mask_map_50": "segm_map_50",
    "mask_map_75": "segm_map_75",
}


def new_metric():
    """Create the COCO-style mAP metric for boxes and masks."""
    return MeanAveragePrecision(iou_type=("bbox", "segm"))


def summarise(metric):
    """Compute the metric and keep the six reported values as plain floats."""
    values = metric.compute()
    return {name: float(values[key]) for name, key in REPORTED_METRICS.items()}


def mean_average_precision(predictions, targets):
    """Box and mask mAP for lists of per-image prediction and target dictionaries.

    Predictions need boxes, scores, labels and boolean masks [N, H, W]; targets need
    boxes, labels and masks.
    """
    metric = new_metric()
    metric.update(predictions, [_target_for_metric(target) for target in targets])
    return summarise(metric)


def _prediction_for_metric(output, mask_threshold):
    # Mask R-CNN returns soft masks shaped [N, 1, H, W]; the metric wants boolean [N, H, W].
    return {
        "boxes": output["boxes"].cpu(),
        "scores": output["scores"].cpu(),
        "labels": output["labels"].cpu(),
        "masks": (output["masks"].cpu() > mask_threshold).squeeze(1),
    }


def _target_for_metric(target):
    return {
        "boxes": target["boxes"].cpu(),
        "labels": target["labels"].cpu(),
        "masks": target["masks"].cpu().bool(),
    }


@torch.no_grad()
def evaluate_model(model, loader, device, mask_threshold=0.5):
    """Run the model over a loader and return box and mask mAP.

    All detections are scored, without a confidence cut-off, as mAP requires.
    """
    model.eval()
    metric = new_metric()
    for batch_images, batch_targets in loader:
        outputs = model([image.to(device) for image in batch_images])
        metric.update(
            [_prediction_for_metric(output, mask_threshold) for output in outputs],
            [_target_for_metric(target) for target in batch_targets],
        )
    return summarise(metric)


def evaluate(checkpoint_path, data_root=None, split_path=None, split_name="test"):
    """Evaluate a checkpoint on one split of the file list saved at training time."""
    device = get_device()
    model, config, _ = load_checkpoint(checkpoint_path, device)
    if data_root:
        config["data"]["root"] = data_root
    split = load_split(split_path or Path(checkpoint_path).parent / "split.json")
    loaders = build_dataloaders(config["data"], split)
    metrics = evaluate_model(
        model, loaders[split_name], device, config["inference"]["mask_threshold"]
    )
    return {"split": split_name, "images": len(split[split_name]), **metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--data-root", help="Override the dataset folder stored in the checkpoint")
    parser.add_argument("--split-file", help="Defaults to split.json next to the checkpoint")
    parser.add_argument("--split", default="test", choices=SPLIT_NAMES)
    parser.add_argument("--output", help="Defaults to <split>_metrics.json next to the checkpoint")
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.data_root, args.split_file, args.split)
    output = Path(args.output or Path(args.checkpoint).parent / f"{args.split}_metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['split']} split, {report['images']} images")
    for name in REPORTED_METRICS:
        print(f"{name:12s} {report[name]:.4f}")
