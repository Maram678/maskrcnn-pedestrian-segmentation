"""Reference point without fine-tuning: the COCO-trained Mask R-CNN's own person class.

python -m pedestrian_maskrcnn.baseline --split-file outputs/split.json --split test

The COCO model is used exactly as torchvision ships it (91 classes). Only its "person"
detections are kept, and they are scored with the same box and mask mAP as the
fine-tuned model, on the same split.
"""

import argparse
import json
from pathlib import Path

from torch import nn
from torchvision.models.detection import maskrcnn_resnet50_fpn

from pedestrian_maskrcnn.data import SPLIT_NAMES, build_dataloaders, load_split
from pedestrian_maskrcnn.evaluate import REPORTED_METRICS, evaluate_model
from pedestrian_maskrcnn.utils import apply_overrides, get_device, load_config

# In torchvision's COCO category list index 1 is "person". The fine-tuned model also uses
# label 1 for a pedestrian, so the kept detections need no relabelling.
COCO_PERSON_LABEL = 1


def keep_person_detections(output):
    """Drop every detection whose COCO class is not person."""
    keep = output["labels"] == COCO_PERSON_LABEL
    return {key: value[keep] for key, value in output.items()}


class PersonOnly(nn.Module):
    """Wrap a COCO detector so that it returns person detections only."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, images):
        return [keep_person_detections(output) for output in self.detector(images)]


def build_coco_person_model(min_size=800, max_size=1333):
    """The COCO-trained Mask R-CNN, unchanged apart from the person-only filter."""
    detector = maskrcnn_resnet50_fpn(weights="DEFAULT", min_size=min_size, max_size=max_size)
    return PersonOnly(detector)


def evaluate_coco_person(config, split, split_name="test", model=None):
    """Box and mask mAP of the COCO person class on one split."""
    device = get_device()
    if model is None:
        model = build_coco_person_model(config["model"]["min_size"], config["model"]["max_size"])
    model = model.to(device)
    loaders = build_dataloaders(config["data"], split)
    metrics = evaluate_model(
        model, loaders[split_name], device, config["inference"]["mask_threshold"]
    )
    return {
        "model": "COCO Mask R-CNN, person class, no fine-tuning",
        "split": split_name,
        "images": len(split[split_name]),
        **metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one config value, e.g. --set data.root=/path",
    )
    parser.add_argument(
        "--split-file",
        default="outputs/split.json",
        help="split.json written by the training run to compare against",
    )
    parser.add_argument("--split", default="test", choices=SPLIT_NAMES)
    parser.add_argument(
        "--output", help="Defaults to coco_person_<split>_metrics.json next to the split file"
    )
    args = parser.parse_args()
    run_config = apply_overrides(load_config(args.config), args.set)
    report = evaluate_coco_person(run_config, load_split(args.split_file), args.split)
    output = Path(
        args.output or Path(args.split_file).parent / f"coco_person_{args.split}_metrics.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['model']}: {report['split']} split, {report['images']} images")
    for name in REPORTED_METRICS:
        print(f"{name:12s} {report[name]:.4f}")
