"""Configuration, seeding and checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from pedestrian_maskrcnn.model import build_model


def load_config(path):
    """Read a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def apply_overrides(config, overrides):
    """Change config values in place from "section.key=value" strings.

    Values are read as YAML, so "null" becomes None and "0.5" a float. Only keys that
    already exist can be set, which catches typos.
    """
    for item in overrides or ():
        key, separator, raw_value = item.partition("=")
        if not separator:
            raise ValueError(f"Override must look like section.key=value, got: {item}")
        *parents, last = key.split(".")
        node = config
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise KeyError(f"Unknown config key: {key}")
            node = node[part]
        if last not in node:
            raise KeyError(f"Unknown config key: {key}")
        node[last] = yaml.safe_load(raw_value)
    return config


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Use a GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path, model, config, epoch, metrics):
    """Save weights with the config needed to rebuild the model."""
    torch.save(
        {"state_dict": model.state_dict(), "config": config, "epoch": epoch, "metrics": metrics},
        path,
    )


def load_checkpoint(path, device):
    """Rebuild a trained model in eval mode. Returns (model, config, checkpoint)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train first with "
            "'python -m pedestrian_maskrcnn.train --config configs/default.yaml'."
        )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = build_model(**config["model"], load_pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), config, checkpoint
