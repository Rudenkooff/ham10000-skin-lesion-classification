"""Reproducible PyTorch DataLoader construction."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import Ham10000Dataset
from .transforms import build_eval_transform, build_train_transform


@dataclass(frozen=True)
class DataPipelineConfig:
    seed: int
    image_size: int
    resize_size: int
    batch_size: int
    num_workers: int
    pin_memory: bool
    manifests: dict[str, str]
    normalization: dict[str, list[float]]
    augmentation: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DataPipelineConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        return cls(**values)

    def as_transform_mapping(self) -> dict[str, object]:
        return {
            "image_size": self.image_size,
            "resize_size": self.resize_size,
            "normalization": self.normalization,
            "augmentation": self.augmentation,
        }


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy from the deterministic PyTorch worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    project_root: str | Path,
    config_path: str | Path = "configs/data.yaml",
) -> tuple[
    dict[str, Ham10000Dataset],
    dict[str, DataLoader],
    DataPipelineConfig,
]:
    project_root = Path(project_root).resolve()
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = DataPipelineConfig.from_yaml(config_path)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    transform_config = config.as_transform_mapping()
    train_transform = build_train_transform(transform_config)
    eval_transform = build_eval_transform(transform_config)

    datasets = {
        split: Ham10000Dataset(
            manifest_path=config.manifests[split],
            project_root=project_root,
            transform=train_transform if split == "train" else eval_transform,
            expected_split=split,
        )
        for split in ("train", "validation", "test")
    }

    loaders: dict[str, DataLoader] = {}
    for split, dataset in datasets.items():
        generator = torch.Generator()
        generator.manual_seed(config.seed)
        loaders[split] = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
            persistent_workers=config.num_workers > 0,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    return datasets, loaders, config
