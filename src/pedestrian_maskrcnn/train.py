"""Fine-tune Mask R-CNN: python -m pedestrian_maskrcnn.train --config configs/default.yaml"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from pedestrian_maskrcnn.data import (
    build_dataloaders,
    list_image_names,
    save_split,
    split_file_names,
)
from pedestrian_maskrcnn.evaluate import evaluate_model
from pedestrian_maskrcnn.model import build_model
from pedestrian_maskrcnn.utils import (
    apply_overrides,
    get_device,
    load_config,
    save_checkpoint,
    set_seed,
)


def train_one_epoch(model, loader, optimizer, device, warmup=None):
    """Run one pass over the training loader and return the mean total loss.

    warmup, if given, is a per-iteration learning-rate scheduler that is stepped after
    every batch until it has run its course.
    """
    model.train()
    epoch_loss = 0.0
    for batch_images, batch_targets in loader:
        batch_images = [image.to(device) for image in batch_images]
        batch_targets = [
            {key: value.to(device) for key, value in target.items()} for target in batch_targets
        ]
        # In train mode the model returns its classification, box, mask and RPN losses.
        loss = sum(model(batch_images, batch_targets).values())
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Training loss became {loss.item()}; try a lower learning rate")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if warmup is not None and warmup.last_epoch < warmup.total_iters:
            warmup.step()
        epoch_loss += loss.item()
    return epoch_loss / len(loader)


def build_scheduler(optimizer, settings):
    """Per-epoch schedule: "step" (StepLR, the default) or "cosine" (to zero over all epochs)."""
    kind = settings.get("lr_schedule", "step")
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=settings["lr_step_size"], gamma=settings["lr_gamma"]
        )
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    raise ValueError(f"Unknown lr_schedule: {kind}")


def build_warmup(optimizer, settings, iterations_per_epoch):
    """Linear learning-rate warm-up over the first iterations of epoch 1, or None.

    The warm-up is kept inside the first epoch so it never overlaps the per-epoch schedule.
    """
    iterations = settings.get("warmup_iters", 0)
    if not iterations:
        return None
    if iterations > iterations_per_epoch:
        raise ValueError(
            f"warmup_iters={iterations} is longer than one epoch ({iterations_per_epoch} batches)"
        )
    return torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=settings.get("warmup_factor", 0.001), total_iters=iterations
    )


def train(config):
    """Train, evaluate on validation after every epoch and keep the best checkpoint."""
    set_seed(config["seed"])
    device = get_device()
    data_cfg, settings = config["data"], config["training"]
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    split = split_file_names(
        list_image_names(data_cfg["root"]),
        data_cfg["val_size"],
        data_cfg["test_size"],
        config["seed"],
    )
    save_split(split, output_dir / "split.json")
    loaders = build_dataloaders(data_cfg, split)

    model = build_model(**config["model"]).to(device)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=settings["learning_rate"],
        momentum=settings["momentum"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = build_scheduler(optimizer, settings)
    warmup = build_warmup(optimizer, settings, len(loaders["train"]))

    history, best_mask_map = [], -math.inf
    for epoch in range(1, settings["epochs"] + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        started = time.perf_counter()
        train_loss = train_one_epoch(
            model, loaders["train"], optimizer, device, warmup if epoch == 1 else None
        )
        scheduler.step()
        val_metrics = evaluate_model(
            model, loaders["val"], device, config["inference"]["mask_threshold"]
        )
        seconds = time.perf_counter() - started
        history.append(
            {"epoch": epoch, "learning_rate": learning_rate, "train_loss": train_loss}
            | {f"val_{name}": value for name, value in val_metrics.items()}
            | {"seconds": round(seconds, 1)}
        )
        print(
            f"Epoch {epoch}/{settings['epochs']} | loss {train_loss:.4f} | lr {learning_rate:g}"
            f" | val box mAP {val_metrics['box_map']:.4f} | val mask mAP"
            f" {val_metrics['mask_map']:.4f} | {seconds:.0f} s",
            flush=True,
        )
        # The task is segmentation, so the mask metric decides which epoch is kept.
        if val_metrics["mask_map"] > best_mask_map:
            best_mask_map = val_metrics["mask_map"]
            save_checkpoint(output_dir / "best.pt", model, config, epoch, val_metrics)
        # Written after every epoch, so a long run that is stopped early keeps its curve.
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one config value, e.g. --set seed=7 --set data.root=/path (repeatable)",
    )
    args = parser.parse_args()
    train(apply_overrides(load_config(args.config), args.set))
