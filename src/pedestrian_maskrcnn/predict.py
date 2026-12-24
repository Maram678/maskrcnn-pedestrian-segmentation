"""Segment pedestrians in one image and save a copy with masks and boxes drawn:
python -m pedestrian_maskrcnn.predict street.png --checkpoint outputs/best.pt
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from pedestrian_maskrcnn.utils import get_device, load_checkpoint


class Predictor:
    """Load a checkpoint once and segment images with it."""

    def __init__(self, checkpoint_path, score_threshold=None):
        self.device = get_device()
        self.model, config, _ = load_checkpoint(checkpoint_path, self.device)
        inference = config["inference"]
        self.mask_threshold = inference["mask_threshold"]
        self.score_threshold = (
            inference["score_threshold"] if score_threshold is None else score_threshold
        )

    @torch.no_grad()
    def predict(self, image):
        """Return boxes [N, 4], scores [N] and boolean masks [N, H, W] above the threshold."""
        tensor = to_tensor(image.convert("RGB")).to(self.device)
        output = self.model([tensor])[0]
        keep = output["scores"] >= self.score_threshold
        return {
            "boxes": output["boxes"][keep].cpu(),
            "scores": output["scores"][keep].cpu(),
            "masks": (output["masks"][keep, 0] > self.mask_threshold).cpu(),
        }

    def draw(self, image, prediction):
        """Return a copy of the image with each predicted mask and box drawn on it."""
        canvas = (to_tensor(image.convert("RGB")) * 255).to(torch.uint8)
        # The drawing helpers reject empty inputs, so an image with no detections is returned as is.
        if len(prediction["scores"]) > 0:
            canvas = draw_segmentation_masks(canvas, prediction["masks"], alpha=0.5)
            labels = [f"person {score:.2f}" for score in prediction["scores"].tolist()]
            canvas = draw_bounding_boxes(
                canvas, prediction["boxes"], labels=labels, colors="red", width=2
            )
        return to_pil_image(canvas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--output", default="outputs/prediction.png")
    parser.add_argument("--score-threshold", type=float, help="Overrides the config value")
    args = parser.parse_args()
    if not Path(args.image).is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")
    predictor = Predictor(args.checkpoint, args.score_threshold)
    with Image.open(args.image) as street:
        result = predictor.predict(street)
        drawn = predictor.draw(street, result)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    drawn.save(args.output)
    print(f"{len(result['scores'])} pedestrians found; image written to {args.output}")
    for box, score in zip(result["boxes"].tolist(), result["scores"].tolist()):
        print(f"{score:.2f}  box {[round(value, 1) for value in box]}")
