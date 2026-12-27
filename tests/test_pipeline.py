"""Tests run on small synthetic Penn-Fudan-style images: no dataset or weight download."""

import json
import math

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision.models._api import WeightsEnum
from torchvision.ops import FrozenBatchNorm2d, masks_to_boxes

from pedestrian_maskrcnn.baseline import (
    build_coco_person_model,
    evaluate_coco_person,
    keep_person_detections,
)
from pedestrian_maskrcnn.data import (
    PennFudanDataset,
    horizontal_flip,
    list_image_names,
    load_split,
    save_split,
    split_file_names,
)
from pedestrian_maskrcnn.evaluate import REPORTED_METRICS, evaluate, mean_average_precision
from pedestrian_maskrcnn.model import build_model
from pedestrian_maskrcnn.predict import Predictor
from pedestrian_maskrcnn.train import build_scheduler, build_warmup, train
from pedestrian_maskrcnn.utils import apply_overrides, load_checkpoint, save_checkpoint

HEIGHT, WIDTH = 64, 96
# (left, top, right, bottom) with exclusive right and bottom, as used for array slicing.
PEOPLE = [(8, 10, 30, 58), (50, 6, 80, 60)]
TINY_MODEL = {
    "weights": None,
    "weights_backbone": None,
    "num_classes": 2,
    "hidden_layer": 256,
    "min_size": 64,
    "max_size": 128,
}


def write_sample(root, name, rectangles, extra_pixels=()):
    """Save one RGB image and its instance-id mask in the Penn-Fudan folder layout."""
    (root / "PNGImages").mkdir(parents=True, exist_ok=True)
    (root / "PedMasks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(name))
    pixels = rng.integers(0, 80, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    instance_map = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for instance_id, (left, top, right, bottom) in enumerate(rectangles, start=1):
        pixels[top:bottom, left:right] += 150
        instance_map[top:bottom, left:right] = instance_id
    for offset, (row, column) in enumerate(extra_pixels, start=len(rectangles) + 1):
        instance_map[row, column] = offset
    Image.fromarray(pixels).save(root / "PNGImages" / f"{name}.png")
    Image.fromarray(instance_map).save(root / "PedMasks" / f"{name}_mask.png")


def make_dataset(root, count):
    """Write `count` images, shifting the two rectangles a little in each one."""
    for index in range(count):
        shifted = [(a + index, b, c + index, d) for a, b, c, d in PEOPLE]
        write_sample(root, f"FudanPed{index:05d}", shifted)
    return root


def tiny_config(root, output_dir):
    return {
        "seed": 42,
        "data": {
            "root": str(root),
            "val_size": 0.25,
            "test_size": 0.25,
            "batch_size": 2,
            "num_workers": 0,
            "hflip_prob": 0.5,
        },
        "model": dict(TINY_MODEL),
        "training": {
            "epochs": 1,
            # Lower than the real default: a random ResNet-50 on 64 px images diverges at 0.005.
            "learning_rate": 0.001,
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "lr_step_size": 3,
            "lr_gamma": 0.1,
            "output_dir": str(output_dir),
        },
        "inference": {"score_threshold": 0.5, "mask_threshold": 0.5},
    }


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Run one tiny training epoch from random weights."""
    root = tmp_path_factory.mktemp("run")
    data_root = make_dataset(root / "PennFudanPed", 8)
    history = train(tiny_config(data_root, root / "out"))
    yield history, root / "out", data_root
    # The checkpoint is about 170 MB; do not leave one behind per test run.
    (root / "out" / "best.pt").unlink(missing_ok=True)


def test_dataset_returns_one_box_label_and_mask_per_person(tmp_path):
    write_sample(tmp_path, "FudanPed00001", PEOPLE)
    image, target = PennFudanDataset(tmp_path)[0]

    assert image.shape == (3, HEIGHT, WIDTH)
    assert image.dtype == torch.float32 and 0.0 <= image.min() and image.max() <= 1.0
    assert target["boxes"].dtype == torch.float32
    # Box corners are the first and last pixel of each rectangle (inclusive).
    assert target["boxes"].tolist() == [[8, 10, 29, 57], [50, 6, 79, 59]]
    assert target["labels"].tolist() == [1, 1] and target["labels"].dtype == torch.int64
    assert target["masks"].shape == (2, HEIGHT, WIDTH) and target["masks"].dtype == torch.uint8
    assert target["masks"][0].sum().item() == (30 - 8) * (58 - 10)


def test_dataset_drops_instances_with_zero_area_boxes(tmp_path):
    # Instance 3 is a single pixel, so its box has no width or height.
    write_sample(tmp_path, "FudanPed00001", PEOPLE, extra_pixels=[(2, 90)])
    _, target = PennFudanDataset(tmp_path)[0]
    assert target["boxes"].shape == (2, 4)
    assert target["masks"].shape == (2, HEIGHT, WIDTH)
    assert len(target["labels"]) == 2


def test_dataset_handles_an_image_without_people(tmp_path):
    write_sample(tmp_path, "FudanPed00001", [])
    _, target = PennFudanDataset(tmp_path)[0]
    assert target["boxes"].shape == (0, 4)
    assert target["masks"].shape == (0, HEIGHT, WIDTH)
    assert target["labels"].shape == (0,)


def test_missing_data_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        list_image_names(tmp_path / "nowhere")
    write_sample(tmp_path, "FudanPed00001", PEOPLE)
    (tmp_path / "PedMasks" / "FudanPed00001_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="FudanPed00001_mask.png"):
        PennFudanDataset(tmp_path)[0]


def test_flip_keeps_boxes_consistent_with_masks(tmp_path):
    write_sample(tmp_path, "FudanPed00001", PEOPLE)
    image, target = PennFudanDataset(tmp_path)[0]
    flipped_image, flipped = horizontal_flip(image, target)

    assert torch.equal(flipped_image, image.flip(-1))
    assert torch.equal(flipped["boxes"], masks_to_boxes(flipped["masks"]))
    assert flipped["boxes"].tolist() == [[66, 10, 87, 57], [16, 6, 45, 59]]
    assert torch.equal(flipped["labels"], target["labels"])
    # The input target must not be modified in place.
    assert target["boxes"].tolist() == [[8, 10, 29, 57], [50, 6, 79, 59]]

    restored_image, restored = horizontal_flip(flipped_image, flipped)
    assert torch.equal(restored_image, image)
    assert torch.equal(restored["boxes"], target["boxes"])
    assert torch.equal(restored["masks"], target["masks"])


def test_flip_is_applied_by_the_dataset_only_when_asked(tmp_path):
    write_sample(tmp_path, "FudanPed00001", PEOPLE)
    plain_image, plain = PennFudanDataset(tmp_path, hflip_prob=0.0)[0]
    flipped_image, flipped = PennFudanDataset(tmp_path, hflip_prob=1.0)[0]
    assert torch.equal(flipped_image, plain_image.flip(-1))
    assert torch.equal(flipped["masks"], plain["masks"].flip(-1))
    assert torch.equal(flipped["boxes"], masks_to_boxes(flipped["masks"]))


def test_split_is_disjoint_and_reproducible(tmp_path):
    names = [f"FudanPed{index:05d}.png" for index in range(40)]
    split = split_file_names(names, 0.15, 0.15, seed=42)

    assert [len(split[name]) for name in ("train", "val", "test")] == [28, 6, 6]
    combined = split["train"] + split["val"] + split["test"]
    assert len(set(combined)) == len(combined) and set(combined) == set(names)
    # Same seed gives the same split whatever order the files are listed in.
    assert split_file_names(names[::-1], 0.15, 0.15, seed=42) == split
    assert split_file_names(names, 0.15, 0.15, seed=7) != split

    save_split(split, tmp_path / "out" / "split.json")
    assert load_split(tmp_path / "out" / "split.json") == split
    with pytest.raises(FileNotFoundError, match="Split file not found"):
        load_split(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="Cannot split"):
        split_file_names(names[:3], 0.15, 0.15, seed=42)


def test_model_returns_losses_in_train_mode_and_predictions_in_eval_mode(tmp_path):
    torch.manual_seed(0)
    write_sample(tmp_path, "FudanPed00001", PEOPLE)
    image, target = PennFudanDataset(tmp_path)[0]
    model = build_model(**TINY_MODEL)

    assert model.roi_heads.box_predictor.cls_score.out_features == 2
    assert model.roi_heads.mask_predictor.mask_fcn_logits.out_channels == 2
    assert model.roi_heads.mask_predictor.conv5_mask.out_channels == 256

    model.train()
    losses = model([image], [target])
    assert set(losses) == {
        "loss_classifier",
        "loss_box_reg",
        "loss_mask",
        "loss_objectness",
        "loss_rpn_box_reg",
    }
    assert all(math.isfinite(loss.item()) for loss in losses.values())

    model.eval()
    with torch.no_grad():
        prediction = model([image])[0]
    count = len(prediction["scores"])
    assert prediction["boxes"].shape == (count, 4)
    assert prediction["labels"].shape == (count,)
    assert prediction["masks"].shape == (count, 1, HEIGHT, WIDTH)


def test_rebuilt_architecture_matches_torchvision_for_pretrained_settings(monkeypatch):
    coco_settings = {**TINY_MODEL, "weights": "DEFAULT"}
    torch.manual_seed(0)
    rebuilt = build_model(**coco_settings, load_pretrained=False)

    # Stand in for the COCO download with random weights of the right shapes, so the real
    # torchvision code path for pretrained weights runs without network access.
    stand_in = build_model(**{**coco_settings, "num_classes": 91}, load_pretrained=False)
    monkeypatch.setattr(
        WeightsEnum, "get_state_dict", lambda *args, **kwargs: stand_in.state_dict()
    )
    reference = build_model(**coco_settings)

    # torchvision uses frozen batch norm with eps 0 for these weights; eps is not part of
    # the state dict, so the rebuilt model has to set it the same way.
    frozen = [module for module in rebuilt.modules() if isinstance(module, FrozenBatchNorm2d)]
    assert frozen and all(module.eps == 0.0 for module in frozen)
    assert not any(isinstance(module, nn.BatchNorm2d) for module in rebuilt.modules())
    assert [type(module) for module in rebuilt.modules()] == [
        type(module) for module in reference.modules()
    ]
    trainable = {name for name, parameter in rebuilt.named_parameters() if parameter.requires_grad}
    assert trainable == {
        name for name, parameter in reference.named_parameters() if parameter.requires_grad
    }

    rebuilt.load_state_dict(reference.state_dict())
    image = torch.rand(3, HEIGHT, WIDTH)
    with torch.no_grad():
        expected = reference.eval()([image])[0]
        actual = rebuilt.eval()([image])[0]
    assert len(expected["scores"]) > 0
    assert all(torch.equal(expected[key], actual[key]) for key in expected)


def test_rebuilt_architecture_matches_torchvision_without_pretrained_weights():
    reference = build_model(**TINY_MODEL)
    rebuilt = build_model(**TINY_MODEL, load_pretrained=False)
    assert any(isinstance(module, nn.BatchNorm2d) for module in rebuilt.modules())
    assert [type(module) for module in rebuilt.modules()] == [
        type(module) for module in reference.modules()
    ]
    shapes = {key: value.shape for key, value in reference.state_dict().items()}
    assert {key: value.shape for key, value in rebuilt.state_dict().items()} == shapes


def test_checkpoint_round_trip_needs_no_download(tmp_path, monkeypatch):
    def no_download(*args, **kwargs):
        raise AssertionError("a checkpoint must load without downloading weights")

    monkeypatch.setattr(WeightsEnum, "get_state_dict", no_download)
    # The stored config still names the pretrained weights the run started from.
    config = {"model": {**TINY_MODEL, "weights": "DEFAULT"}}
    torch.manual_seed(0)
    model = build_model(**config["model"], load_pretrained=False)
    save_checkpoint(tmp_path / "model.pt", model, config, epoch=3, metrics={"mask_map": 0.5})

    reloaded, loaded_config, checkpoint = load_checkpoint(
        tmp_path / "model.pt", torch.device("cpu")
    )
    assert checkpoint["epoch"] == 3 and checkpoint["metrics"] == {"mask_map": 0.5}
    assert loaded_config == config and not reloaded.training
    image = torch.rand(3, HEIGHT, WIDTH)
    with torch.no_grad():
        expected = model.eval()([image])[0]
        actual = reloaded([image])[0]
    assert len(expected["scores"]) > 0
    assert all(torch.equal(expected[key], actual[key]) for key in expected)

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(tmp_path / "missing.pt", torch.device("cpu"))


def test_map_is_one_when_predictions_equal_targets():
    masks = torch.zeros((2, HEIGHT, WIDTH), dtype=torch.uint8)
    for index, (left, top, right, bottom) in enumerate(PEOPLE):
        masks[index, top:bottom, left:right] = 1
    target = {"boxes": masks_to_boxes(masks), "labels": torch.ones(2, dtype=torch.int64)}
    perfect = {**target, "masks": masks.bool(), "scores": torch.tensor([0.9, 0.8])}
    metrics = mean_average_precision([perfect], [{**target, "masks": masks}])
    assert set(metrics) == set(REPORTED_METRICS)
    assert all(value == pytest.approx(1.0) for value in metrics.values())

    # The same detections moved to where nobody is standing must score zero.
    wrong_masks = torch.zeros_like(masks)
    wrong_masks[:, 0:5, 0:5] = 1
    wrong = {**perfect, "boxes": masks_to_boxes(wrong_masks), "masks": wrong_masks.bool()}
    metrics = mean_average_precision([wrong], [{**target, "masks": masks}])
    assert all(value == pytest.approx(0.0) for value in metrics.values())


def test_training_writes_history_split_and_checkpoint(trained):
    history, output_dir, _ = trained
    assert len(history) == 1
    assert math.isfinite(history[0]["train_loss"])
    assert history[0]["learning_rate"] == 0.001
    assert {f"val_{name}" for name in REPORTED_METRICS} <= set(history[0])
    assert json.loads((output_dir / "history.json").read_text(encoding="utf-8")) == history

    split = load_split(output_dir / "split.json")
    assert [len(split[name]) for name in ("train", "val", "test")] == [4, 2, 2]
    _, config, checkpoint = load_checkpoint(output_dir / "best.pt", torch.device("cpu"))
    assert checkpoint["epoch"] == 1
    assert config["model"] == TINY_MODEL


def test_evaluate_reports_box_and_mask_map_on_the_test_split(trained):
    _, output_dir, _ = trained
    report = evaluate(output_dir / "best.pt")
    assert report["split"] == "test" and report["images"] == 2
    # One epoch from random weights learns nothing useful; only the range is checked.
    assert all(0.0 <= report[name] <= 1.0 for name in REPORTED_METRICS)


def test_predict_returns_thresholded_masks_and_draws_them(trained, tmp_path):
    _, output_dir, data_root = trained
    # Threshold 0 keeps whatever the barely trained model detects.
    predictor = Predictor(output_dir / "best.pt", score_threshold=0.0)
    assert predictor.mask_threshold == 0.5
    with Image.open(data_root / "PNGImages" / "FudanPed00000.png") as file:
        image = file.convert("RGB")
    prediction = predictor.predict(image)
    count = len(prediction["scores"])
    assert prediction["boxes"].shape == (count, 4)
    assert prediction["masks"].shape == (count, HEIGHT, WIDTH)
    assert prediction["masks"].dtype == torch.bool

    # A model trained for one epoch may detect nothing, so the drawing is checked with
    # a known prediction: the two rectangles that were painted into the image.
    masks = torch.zeros((2, HEIGHT, WIDTH), dtype=torch.bool)
    for index, (left, top, right, bottom) in enumerate(PEOPLE):
        masks[index, top:bottom, left:right] = True
    known = {"boxes": masks_to_boxes(masks), "scores": torch.tensor([0.9, 0.8]), "masks": masks}
    before = np.array(image)
    after = np.array(predictor.draw(image, known))
    assert after.shape == before.shape
    covered = masks.any(dim=0).numpy()
    assert (after[covered] != before[covered]).any(axis=-1).mean() > 0.9
    # A box edge is drawn in pure red; a pixel far from both people is left alone.
    assert after[30, 8].tolist() == [255, 0, 0]
    assert np.array_equal(after[HEIGHT - 1, WIDTH - 1], before[HEIGHT - 1, WIDTH - 1])

    nothing = {key: value[:0] for key, value in known.items()}
    assert np.array_equal(np.array(predictor.draw(image, nothing)), before)

    predictor.draw(image, known).save(tmp_path / "prediction.png")
    with Image.open(tmp_path / "prediction.png") as saved:
        assert saved.size == (WIDTH, HEIGHT) and saved.mode == "RGB"


def test_overrides_set_nested_values_and_reject_unknown_keys():
    config = {"seed": 42, "model": {"weights": "DEFAULT"}, "data": {"hflip_prob": 0.5}}
    apply_overrides(config, ["seed=7", "model.weights=null", "data.hflip_prob=0"])
    assert config == {"seed": 7, "model": {"weights": None}, "data": {"hflip_prob": 0}}
    with pytest.raises(KeyError, match="Unknown config key"):
        apply_overrides(config, ["model.wieghts=null"])
    with pytest.raises(KeyError, match="Unknown config key"):
        apply_overrides(config, ["nothing.weights=null"])
    with pytest.raises(ValueError, match="section.key=value"):
        apply_overrides(config, ["seed"])


def test_person_filter_keeps_only_coco_person_detections():
    output = {
        "boxes": torch.tensor([[0.0, 0, 5, 5], [1, 1, 6, 6], [2, 2, 7, 7]]),
        "labels": torch.tensor([1, 3, 1]),
        "scores": torch.tensor([0.9, 0.8, 0.7]),
        "masks": torch.rand(3, 1, HEIGHT, WIDTH),
    }
    kept = keep_person_detections(output)
    assert kept["labels"].tolist() == [1, 1]
    assert kept["scores"].tolist() == pytest.approx([0.9, 0.7])
    assert torch.equal(kept["boxes"], output["boxes"][[0, 2]])
    assert kept["masks"].shape == (2, 1, HEIGHT, WIDTH)


def test_coco_person_baseline_reports_map_on_a_saved_split(trained, monkeypatch):
    _, output_dir, data_root = trained
    # Random weights of the COCO model's shapes stand in for the download.
    torch.manual_seed(0)
    stand_in = build_model(
        **{**TINY_MODEL, "weights": "DEFAULT", "num_classes": 91}, load_pretrained=False
    )
    monkeypatch.setattr(
        WeightsEnum, "get_state_dict", lambda *args, **kwargs: stand_in.state_dict()
    )
    model = build_coco_person_model(min_size=64, max_size=128)
    assert model.detector.roi_heads.box_predictor.cls_score.out_features == 91

    with torch.no_grad():
        outputs = model.eval()([torch.rand(3, HEIGHT, WIDTH)])
    assert set(outputs[0]["labels"].tolist()) <= {1}

    config = tiny_config(data_root, output_dir)
    report = evaluate_coco_person(config, load_split(output_dir / "split.json"), "test", model)
    assert report["split"] == "test" and report["images"] == 2
    assert all(0.0 <= report[name] <= 1.0 for name in REPORTED_METRICS)


def test_color_jitter_changes_pixels_only_and_only_when_asked(tmp_path):
    write_sample(tmp_path, "FudanPed00001", PEOPLE)
    plain_image, plain = PennFudanDataset(tmp_path)[0]
    torch.manual_seed(0)
    jittered_image, jittered = PennFudanDataset(tmp_path, color_jitter=0.4)[0]
    assert jittered_image.shape == plain_image.shape
    assert not torch.equal(jittered_image, plain_image)
    assert 0.0 <= jittered_image.min() and jittered_image.max() <= 1.0
    assert torch.equal(jittered["boxes"], plain["boxes"])
    assert torch.equal(jittered["masks"], plain["masks"])


def _optimizer(lr=0.005):
    return torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=lr, momentum=0.9)


def test_default_schedule_is_unchanged_step_lr_without_warmup():
    settings = {"epochs": 20, "lr_step_size": 8, "lr_gamma": 0.1}
    optimizer = _optimizer()
    scheduler = build_scheduler(optimizer, settings)
    assert build_warmup(optimizer, settings, 60) is None
    rates = []
    for _ in range(20):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == rates[7] == pytest.approx(0.005)
    assert rates[8] == pytest.approx(0.0005) and rates[16] == pytest.approx(0.00005)


def test_warmup_ramps_up_in_the_first_epoch_then_cosine_decays():
    settings = {
        "epochs": 4,
        "lr_schedule": "cosine",
        "warmup_iters": 5,
        "warmup_factor": 0.01,
        "lr_step_size": 8,
        "lr_gamma": 0.1,
    }
    optimizer = _optimizer()
    scheduler = build_scheduler(optimizer, settings)
    warmup = build_warmup(optimizer, settings, iterations_per_epoch=10)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.00005)
    for _ in range(10):  # one epoch of batches, as train_one_epoch steps it
        optimizer.step()
        if warmup.last_epoch < warmup.total_iters:
            warmup.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.005)
    per_epoch = []
    for _ in range(4):
        scheduler.step()
        per_epoch.append(optimizer.param_groups[0]["lr"])
    assert per_epoch[0] < 0.005 and per_epoch == sorted(per_epoch, reverse=True)
    assert per_epoch[-1] == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(ValueError, match="longer than one epoch"):
        build_warmup(_optimizer(), settings, iterations_per_epoch=3)
    with pytest.raises(ValueError, match="Unknown lr_schedule"):
        build_scheduler(_optimizer(), {**settings, "lr_schedule": "linear"})
