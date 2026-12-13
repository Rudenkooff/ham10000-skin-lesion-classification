"""PyTorch Dataset implementation backed by HAM10000 CSV manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


CLASS_TO_INDEX = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}
INDEX_TO_CLASS = {index: code for code, index in CLASS_TO_INDEX.items()}
CLASS_NAMES_RU = {
    "akiec": "Актинический кератоз",
    "bcc": "Базальноклеточная карцинома",
    "bkl": "Доброкачественные кератозы",
    "df": "Дерматофиброма",
    "mel": "Меланома",
    "nv": "Меланоцитарный невус",
    "vasc": "Сосудистые образования",
}
REQUIRED_COLUMNS = {"lesion_id", "image_id", "dx", "split", "image_path"}


class Ham10000Dataset(Dataset[dict[str, object]]):
    """Load HAM10000 images from one generated split manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        project_root: str | Path,
        transform: Callable | None = None,
        expected_split: str | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_absolute():
            self.manifest_path = self.project_root / self.manifest_path
        self.manifest_path = self.manifest_path.resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Манифест не найден: {self.manifest_path}")

        self.metadata = pd.read_csv(self.manifest_path)
        missing_columns = sorted(REQUIRED_COLUMNS - set(self.metadata.columns))
        if missing_columns:
            raise ValueError(f"В манифесте отсутствуют столбцы: {missing_columns}")
        if self.metadata.empty:
            raise ValueError(f"Манифест не содержит записей: {self.manifest_path}")

        unknown_classes = sorted(set(self.metadata["dx"]) - set(CLASS_TO_INDEX))
        if unknown_classes:
            raise ValueError(f"Неизвестные диагностические классы: {unknown_classes}")

        if expected_split is not None:
            actual_splits = set(self.metadata["split"])
            if actual_splits != {expected_split}:
                raise ValueError(
                    f"Ожидалась выборка {expected_split}, получено: {sorted(actual_splits)}"
                )

        self.transform = transform
        self.labels = self.metadata["dx"].map(CLASS_TO_INDEX).astype("int64").tolist()

        self.image_paths: list[Path] = []
        missing_paths: list[Path] = []
        for relative_path in self.metadata["image_path"]:
            path = Path(relative_path)
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            self.image_paths.append(path)
            if not path.is_file():
                missing_paths.append(path)
        if missing_paths:
            raise FileNotFoundError(
                f"Не найдено изображений: {len(missing_paths)}; пример: {missing_paths[0]}"
            )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.metadata.iloc[index]
        image_path = self.image_paths[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            else:
                image = image.copy()

        return {
            "image": image,
            "label": torch.tensor(self.labels[index], dtype=torch.long),
            "image_id": str(row["image_id"]),
            "lesion_id": str(row["lesion_id"]),
            "class_code": str(row["dx"]),
            "image_path": str(image_path),
        }

    def class_counts(self) -> pd.Series:
        """Return image counts in stable model-label order."""
        return (
            self.metadata["dx"]
            .value_counts()
            .reindex(CLASS_TO_INDEX, fill_value=0)
            .astype(int)
        )

    def class_weights(self) -> torch.Tensor:
        """Return balanced inverse-frequency weights for CrossEntropyLoss."""
        counts = self.class_counts()
        if counts.eq(0).any():
            missing = counts[counts.eq(0)].index.tolist()
            raise ValueError(f"Невозможно рассчитать веса: отсутствуют классы {missing}")
        weights = len(self) / (len(CLASS_TO_INDEX) * counts.astype(float))
        return torch.tensor(weights.to_numpy(), dtype=torch.float32)
