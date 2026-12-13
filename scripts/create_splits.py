"""Create reproducible, leakage-free HAM10000 train/validation/test splits.

Splitting is performed at the lesion level: every image that belongs to one
``lesion_id`` is assigned to exactly one subset. The source images are not
copied; CSV manifests contain their project-relative paths.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ham10000"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
SPLIT_ORDER = ["train", "validation", "test"]
CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Создание воспроизводимого разбиения HAM10000 по lesion_id."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument(
        "--validation-ratio", type=float, default=DEFAULT_VALIDATION_RATIO
    )
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    return parser.parse_args()


def validate_ratios(train: float, validation: float, test: float) -> None:
    ratios = {"train": train, "validation": validation, "test": test}
    if any(value <= 0 or value >= 1 for value in ratios.values()):
        raise ValueError(f"Все доли должны находиться между 0 и 1: {ratios}")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"Сумма долей должна равняться 1.0: {ratios}")


def find_metadata(dataset_dir: Path) -> Path:
    matches = list(dataset_dir.rglob("HAM10000_metadata.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            "Ожидался ровно один HAM10000_metadata.csv, "
            f"но найдено: {len(matches)}"
        )
    return matches[0]


def build_image_index(dataset_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in dataset_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in index:
                raise ValueError(f"Повторяющийся файл изображения: {path.stem}")
            index[path.stem] = path.resolve()
    return index


def create_lesion_assignments(
    metadata: pd.DataFrame,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> pd.DataFrame:
    diagnoses_per_lesion = metadata.groupby("lesion_id")["dx"].nunique()
    inconsistent = diagnoses_per_lesion[diagnoses_per_lesion.ne(1)]
    if not inconsistent.empty:
        raise ValueError(
            "Некоторые lesion_id связаны более чем с одним диагнозом: "
            f"{inconsistent.index.tolist()[:10]}"
        )

    lesions = (
        metadata.groupby("lesion_id", as_index=False)
        .agg(dx=("dx", "first"), image_count=("image_id", "size"))
        .sort_values("lesion_id")
        .reset_index(drop=True)
    )

    remainder_ratio = validation_ratio + test_ratio
    train_lesions, remainder_lesions = train_test_split(
        lesions,
        test_size=remainder_ratio,
        random_state=seed,
        stratify=lesions["dx"],
    )
    relative_test_ratio = test_ratio / remainder_ratio
    validation_lesions, test_lesions = train_test_split(
        remainder_lesions,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=remainder_lesions["dx"],
    )

    assignments = pd.concat(
        [
            train_lesions.assign(split="train"),
            validation_lesions.assign(split="validation"),
            test_lesions.assign(split="test"),
        ],
        ignore_index=True,
    )
    return assignments[["lesion_id", "dx", "image_count", "split"]]


def attach_paths(
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
    image_index: dict[str, Path],
) -> pd.DataFrame:
    manifest = metadata.merge(
        assignments[["lesion_id", "split"]],
        on="lesion_id",
        how="left",
        validate="many_to_one",
    )
    manifest["image_path"] = manifest["image_id"].map(image_index)
    manifest["image_path"] = manifest["image_path"].map(
        lambda path: path.relative_to(PROJECT_ROOT).as_posix() if isinstance(path, Path) else ""
    )
    manifest["split"] = pd.Categorical(
        manifest["split"], categories=SPLIT_ORDER, ordered=True
    )
    return manifest.sort_values(
        ["split", "dx", "lesion_id", "image_id"]
    ).reset_index(drop=True)


def build_validation_table(
    manifest: pd.DataFrame,
    assignments: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    checks: list[tuple[str, object, bool]] = []
    lesion_sets = {
        split: set(assignments.loc[assignments["split"].eq(split), "lesion_id"])
        for split in SPLIT_ORDER
    }
    for left, right in combinations(SPLIT_ORDER, 2):
        overlap = len(lesion_sets[left] & lesion_sets[right])
        checks.append((f"{left}_{right}_lesion_overlap", overlap, overlap == 0))

    image_split_counts = manifest.groupby("image_id", observed=True)["split"].nunique()
    duplicated_across_splits = int(image_split_counts.gt(1).sum())
    checks.extend(
        [
            ("images_assigned_to_multiple_splits", duplicated_across_splits, duplicated_across_splits == 0),
            ("unassigned_metadata_rows", int(manifest["split"].isna().sum()), not manifest["split"].isna().any()),
            ("missing_image_paths", int(manifest["image_path"].eq("").sum()), not manifest["image_path"].eq("").any()),
            ("manifest_rows_match_metadata", len(manifest), len(manifest) == len(metadata)),
            ("unique_image_ids_match_metadata", manifest["image_id"].nunique(), manifest["image_id"].nunique() == metadata["image_id"].nunique()),
        ]
    )
    for split in SPLIT_ORDER:
        present_classes = set(manifest.loc[manifest["split"].eq(split), "dx"])
        all_classes_present = set(CLASS_ORDER).issubset(present_classes)
        checks.append((f"all_classes_present_in_{split}", all_classes_present, all_classes_present))

    table = pd.DataFrame(checks, columns=["check", "value", "passed"])
    table["passed"] = table["passed"].astype(bool)
    return table


def build_split_summary(
    manifest: pd.DataFrame,
    assignments: pd.DataFrame,
    target_ratios: dict[str, float],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split in SPLIT_ORDER:
        image_count = int(manifest["split"].eq(split).sum())
        lesion_count = int(assignments["split"].eq(split).sum())
        rows.append(
            {
                "split": split,
                "target_percentage": target_ratios[split] * 100,
                "image_count": image_count,
                "image_percentage": image_count / len(manifest) * 100,
                "lesion_count": lesion_count,
                "lesion_percentage": lesion_count / len(assignments) * 100,
            }
        )
    return pd.DataFrame(rows)


def build_class_distribution(manifest: pd.DataFrame) -> pd.DataFrame:
    distribution = (
        manifest.groupby(["split", "dx"], observed=True)
        .size()
        .rename("image_count")
        .reset_index()
    )
    distribution["within_split_percentage"] = distribution.groupby("split", observed=True)[
        "image_count"
    ].transform(lambda counts: counts / counts.sum() * 100)
    distribution["within_class_percentage"] = distribution.groupby("dx")[
        "image_count"
    ].transform(lambda counts: counts / counts.sum() * 100)
    return distribution.sort_values(["split", "dx"]).reset_index(drop=True)


def save_split_figure(
    summary: pd.DataFrame,
    class_distribution: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.family"] = "DejaVu Sans"

    heatmap_data = class_distribution.pivot(
        index="dx", columns="split", values="within_split_percentage"
    ).reindex(index=CLASS_ORDER, columns=SPLIT_ORDER)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6.5),
        gridspec_kw={"width_ratios": [0.9, 1.4]},
    )
    bars = axes[0].bar(
        summary["split"],
        summary["image_count"],
        color=["#4C78A8", "#F58518", "#54A24B"],
    )
    axes[0].set_title("Размер выборок")
    axes[0].set_xlabel("Выборка")
    axes[0].set_ylabel("Количество изображений")
    for bar, row in zip(bars, summary.itertuples(index=False)):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{row.image_count}\n({row.image_percentage:.1f}%)",
            ha="center",
            va="bottom",
        )

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        cbar_kws={"label": "% изображений внутри выборки"},
        ax=axes[1],
    )
    axes[1].set_title("Доля диагностических классов")
    axes[1].set_xlabel("Выборка")
    axes[1].set_ylabel("Диагностический класс")

    fig.suptitle(
        "Распределение HAM10000 после разбиения по lesion_id",
        fontsize=17,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "split_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.validation_ratio, args.test_ratio)

    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Каталог датасета не найден: {dataset_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(find_metadata(dataset_dir))
    image_index = build_image_index(dataset_dir)
    assignments = create_lesion_assignments(
        metadata,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    manifest = attach_paths(metadata, assignments, image_index)

    target_ratios = {
        "train": args.train_ratio,
        "validation": args.validation_ratio,
        "test": args.test_ratio,
    }
    validation = build_validation_table(manifest, assignments, metadata)
    if not validation["passed"].all():
        failed = validation.loc[~validation["passed"], "check"].tolist()
        raise RuntimeError(f"Разбиение не прошло проверки: {failed}")

    summary = build_split_summary(manifest, assignments, target_ratios)
    class_distribution = build_class_distribution(manifest)

    manifest.to_csv(output_dir / "ham10000_splits.csv", index=False, encoding="utf-8-sig")
    assignments.sort_values(["split", "dx", "lesion_id"]).to_csv(
        output_dir / "lesion_assignments.csv", index=False, encoding="utf-8-sig"
    )
    for split in SPLIT_ORDER:
        manifest.loc[manifest["split"].eq(split)].to_csv(
            output_dir / f"{split}.csv", index=False, encoding="utf-8-sig"
        )

    summary.to_csv(METRICS_DIR / "split_summary.csv", index=False, encoding="utf-8-sig")
    class_distribution.to_csv(
        METRICS_DIR / "split_class_distribution.csv", index=False, encoding="utf-8-sig"
    )
    validation.to_csv(
        METRICS_DIR / "split_validation.csv", index=False, encoding="utf-8-sig"
    )

    config = {
        "dataset": "HAM10000",
        "method": "two-stage stratified lesion-level split",
        "group_column": "lesion_id",
        "stratification_column": "dx",
        "random_seed": args.seed,
        "target_ratios": target_ratios,
        "metadata_rows": len(metadata),
        "unique_lesions": int(metadata["lesion_id"].nunique()),
        "scikit_learn_version": sklearn.__version__,
    }
    (output_dir / "split_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    save_split_figure(summary, class_distribution)

    print("\n=== Итоговое разбиение HAM10000 ===")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print("\nКоличество изображений каждого класса:")
    print(
        class_distribution.pivot(index="dx", columns="split", values="image_count")
        .reindex(index=CLASS_ORDER, columns=SPLIT_ORDER)
        .to_string()
    )
    print("\nПроверка отсутствия утечки:")
    print(validation.to_string(index=False))
    print(f"\nМанифесты сохранены в: {output_dir}")
    print(f"Диаграмма сохранена в: {FIGURES_DIR / 'split_distribution.png'}")


if __name__ == "__main__":
    main()
