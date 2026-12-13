"""Image preprocessing and augmentation policies for HAM10000."""

from __future__ import annotations

from collections.abc import Mapping

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def build_train_transform(config: Mapping[str, object]) -> transforms.Compose:
    """Build stochastic transformations used only for the training split."""
    augmentation = config["augmentation"]
    normalization = config["normalization"]
    image_size = int(config["image_size"])
    rotation_fill = tuple(
        round(255 * float(channel_mean)) for channel_mean in normalization["mean"]
    )

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=tuple(augmentation["random_resized_crop_scale"]),
                ratio=tuple(augmentation["random_resized_crop_ratio"]),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(
                p=float(augmentation["horizontal_flip_probability"])
            ),
            transforms.RandomVerticalFlip(
                p=float(augmentation["vertical_flip_probability"])
            ),
            transforms.RandomRotation(
                degrees=float(augmentation["rotation_degrees"]),
                interpolation=InterpolationMode.BILINEAR,
                fill=rotation_fill,
            ),
            transforms.ColorJitter(
                brightness=float(augmentation["brightness"]),
                contrast=float(augmentation["contrast"]),
                saturation=float(augmentation["saturation"]),
                hue=float(augmentation["hue"]),
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalization["mean"],
                std=normalization["std"],
            ),
        ]
    )


def build_eval_transform(config: Mapping[str, object]) -> transforms.Compose:
    """Build deterministic preprocessing for validation and test splits."""
    normalization = config["normalization"]
    return transforms.Compose(
        [
            transforms.Resize(
                int(config["resize_size"]),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.CenterCrop(int(config["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalization["mean"],
                std=normalization["std"],
            ),
        ]
    )
