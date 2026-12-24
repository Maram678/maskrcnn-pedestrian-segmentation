"""Mask R-CNN (ResNet-50 FPN) with box and mask heads resized for the pedestrian class."""

from torch import nn
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import (
    MaskRCNN,
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d


def replace_heads(model, num_classes, hidden_layer):
    """Swap the box and mask predictors for new ones with num_classes outputs."""
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model


def _architecture_without_weights(weights, weights_backbone, **kwargs):
    """Build the layers maskrcnn_resnet50_fpn would build for these settings, downloading nothing.

    torchvision uses frozen batch norm whenever pretrained weights are involved and ordinary
    batch norm otherwise, so a checkpoint only loads into the matching variant.
    """
    weights = MaskRCNN_ResNet50_FPN_Weights.verify(weights)
    weights_backbone = None if weights is not None else ResNet50_Weights.verify(weights_backbone)
    pretrained = weights is not None or weights_backbone is not None
    backbone = resnet_fpn_backbone(
        backbone_name="resnet50",
        weights=None,
        norm_layer=FrozenBatchNorm2d if pretrained else nn.BatchNorm2d,
        trainable_layers=3 if pretrained else 5,
    )
    model = MaskRCNN(backbone, num_classes=91, **kwargs)
    if weights == MaskRCNN_ResNet50_FPN_Weights.COCO_V1:
        # torchvision sets eps to 0 when it loads these weights; eps is not stored in a
        # state dict, so it has to be repeated here to get the same outputs.
        for module in model.modules():
            if isinstance(module, FrozenBatchNorm2d):
                module.eps = 0.0
    return model


def build_model(
    num_classes=2,
    hidden_layer=256,
    weights="DEFAULT",
    weights_backbone="IMAGENET1K_V1",
    min_size=800,
    max_size=1333,
    load_pretrained=True,
):
    """Create Mask R-CNN and replace its heads.

    weights="DEFAULT" starts from the COCO-trained detector. weights=None keeps only the
    ImageNet backbone named by weights_backbone (or nothing when that is None too).
    load_pretrained=False builds the same layers without any download, for loading a
    checkpoint saved by the training script.
    """
    builder = maskrcnn_resnet50_fpn if load_pretrained else _architecture_without_weights
    model = builder(
        weights=weights, weights_backbone=weights_backbone, min_size=min_size, max_size=max_size
    )
    return replace_heads(model, num_classes, hidden_layer)
