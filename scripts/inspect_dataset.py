"""Audit the local HAM10000 dataset and create reproducible report artifacts.

The script is intentionally read-only with respect to the source dataset. All
generated tables and figures are written under ``reports/``.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ham10000"
DEFAULT_METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CLASS_NAMES_RU = {
    "akiec": "Актинический кератоз",
    "bcc": "Базальноклеточная карцинома",
    "bkl": "Доброкачественные кератозы",
    "df": "Дерматофиброма",
    "mel": "Меланома",
    "nv": "Меланоцитарный невус",
    "vasc": "Сосудистые образования",
}
REQUIRED_COLUMNS = {
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Проверка целостности и состава датасета HAM10000."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Каталог распакованного датасета HAM10000.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Количество потоков для проверки изображений.",
    )
    parser.add_argument(
        "--skip-image-verification",
        action="store_true",
        help="Не декодировать изображения (быстрая проверка только структуры).",
    )
    return parser.parse_args()


def find_metadata_file(dataset_dir: Path) -> Path:
    candidates = list(dataset_dir.rglob("HAM10000_metadata.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Ожидался ровно один HAM10000_metadata.csv, "
            f"но найдено: {len(candidates)}"
        )
    return candidates[0]


def find_image_files(dataset_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def inspect_image(path: Path) -> dict[str, object]:
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            mode = image.mode
        return {
            "image_id": path.stem,
            "path": str(path),
            "width": width,
            "height": height,
            "mode": mode,
            "error": "",
        }
    except Exception as exc:  # Pillow exposes several decoder-specific errors.
        return {
            "image_id": path.stem,
            "path": str(path),
            "width": pd.NA,
            "height": pd.NA,
            "mode": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def verify_images(image_files: list[Path], workers: int) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        records = list(executor.map(inspect_image, image_files))
    return pd.DataFrame.from_records(records)


def build_class_table(metadata: pd.DataFrame) -> pd.DataFrame:
    image_counts = metadata.groupby("dx").size().rename("image_count")
    lesion_counts = metadata.groupby("dx")["lesion_id"].nunique().rename("lesion_count")
    table = pd.concat([image_counts, lesion_counts], axis=1).reset_index()
    table["class_name_ru"] = table["dx"].map(CLASS_NAMES_RU).fillna("Неизвестный класс")
    table["image_percentage"] = table["image_count"] / len(metadata) * 100
    return table.sort_values("image_count", ascending=False).reset_index(drop=True)


def save_class_distribution(class_table: pd.DataFrame, output_path: Path) -> None:
    plot_table = class_table.sort_values("image_count", ascending=True)
    labels = [
        f"{code} — {name}"
        for code, name in zip(plot_table["dx"], plot_table["class_name_ru"])
    ]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars = ax.barh(labels, plot_table["image_count"], color="#2C7FB8")
    ax.set_title("Распределение изображений HAM10000 по диагностическим классам")
    ax.set_xlabel("Количество изображений")
    ax.set_ylabel("Диагностический класс")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    total = int(plot_table["image_count"].sum())
    for bar, count in zip(bars, plot_table["image_count"]):
        percentage = count / total * 100
        ax.text(
            bar.get_width() + max(total * 0.005, 5),
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({percentage:.1f}%)",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, plot_table["image_count"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Каталог датасета не найден: {dataset_dir}")

    DEFAULT_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metadata_path = find_metadata_file(dataset_dir)
    image_files = find_image_files(dataset_dir)
    metadata = pd.read_csv(metadata_path)

    missing_columns = sorted(REQUIRED_COLUMNS - set(metadata.columns))
    if missing_columns:
        raise ValueError(f"В метаданных отсутствуют столбцы: {missing_columns}")

    metadata_ids = set(metadata["image_id"].astype(str))
    image_id_counts = Counter(path.stem for path in image_files)
    file_ids = set(image_id_counts)

    missing_image_ids = sorted(metadata_ids - file_ids)
    unreferenced_image_ids = sorted(file_ids - metadata_ids)
    duplicate_file_ids = sorted(
        image_id for image_id, count in image_id_counts.items() if count > 1
    )

    class_table = build_class_table(metadata)
    missing_values = (
        metadata.isna()
        .sum()
        .rename("missing_count")
        .to_frame()
        .assign(missing_percentage=lambda frame: frame["missing_count"] / len(metadata) * 100)
        .reset_index(names="column")
    )

    image_details = pd.DataFrame()
    corrupted_count: int | str = "not_checked"
    unique_resolutions: int | str = "not_checked"
    non_rgb_count: int | str = "not_checked"

    if not args.skip_image_verification:
        print(f"Проверка {len(image_files)} изображений ({args.workers} потоков)...")
        image_details = verify_images(image_files, args.workers)
        corrupted_count = int(image_details["error"].ne("").sum())
        valid_images = image_details[image_details["error"].eq("")].copy()
        unique_resolutions = int(
            valid_images[["width", "height"]].drop_duplicates().shape[0]
        )
        non_rgb_count = int(valid_images["mode"].ne("RGB").sum())

        resolution_table = (
            valid_images.groupby(["width", "height", "mode"], dropna=False)
            .size()
            .rename("image_count")
            .reset_index()
            .sort_values("image_count", ascending=False)
        )
        resolution_table.to_csv(
            DEFAULT_METRICS_DIR / "resolution_distribution.csv",
            index=False,
            encoding="utf-8-sig",
        )

        image_details[image_details["error"].ne("")].to_csv(
            DEFAULT_METRICS_DIR / "corrupted_images.csv",
            index=False,
            encoding="utf-8-sig",
        )

    issues: list[dict[str, str]] = []
    issues.extend(
        {"issue": "missing_image_file", "image_id": image_id}
        for image_id in missing_image_ids
    )
    issues.extend(
        {"issue": "image_without_metadata", "image_id": image_id}
        for image_id in unreferenced_image_ids
    )
    issues.extend(
        {"issue": "duplicate_image_file", "image_id": image_id}
        for image_id in duplicate_file_ids
    )
    pd.DataFrame(issues, columns=["issue", "image_id"]).to_csv(
        DEFAULT_METRICS_DIR / "dataset_file_issues.csv",
        index=False,
        encoding="utf-8-sig",
    )

    lesion_sizes = metadata.groupby("lesion_id").size()
    summary_rows = [
        ("dataset", "metadata_file", str(metadata_path)),
        ("dataset", "metadata_rows", len(metadata)),
        ("dataset", "image_files", len(image_files)),
        ("dataset", "diagnostic_classes", metadata["dx"].nunique()),
        ("dataset", "unique_lesions", metadata["lesion_id"].nunique()),
        ("dataset", "lesions_with_multiple_images", int((lesion_sizes > 1).sum())),
        ("integrity", "duplicate_metadata_image_ids", int(metadata["image_id"].duplicated().sum())),
        ("integrity", "duplicate_image_files", len(duplicate_file_ids)),
        ("integrity", "missing_image_files", len(missing_image_ids)),
        ("integrity", "images_without_metadata", len(unreferenced_image_ids)),
        ("integrity", "corrupted_images", corrupted_count),
        ("images", "unique_resolutions", unique_resolutions),
        ("images", "non_rgb_images", non_rgb_count),
    ]
    summary = pd.DataFrame(summary_rows, columns=["category", "metric", "value"])

    summary.to_csv(
        DEFAULT_METRICS_DIR / "dataset_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    class_table.to_csv(
        DEFAULT_METRICS_DIR / "class_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )
    missing_values.to_csv(
        DEFAULT_METRICS_DIR / "missing_metadata_values.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_class_distribution(
        class_table,
        DEFAULT_FIGURES_DIR / "class_distribution.png",
    )

    print("\n=== Сводка HAM10000 ===")
    for row in summary.itertuples(index=False):
        print(f"{row.metric}: {row.value}")
    print("\nРаспределение классов:")
    print(
        class_table[["dx", "class_name_ru", "image_count", "image_percentage"]]
        .to_string(index=False, formatters={"image_percentage": "{:.2f}%".format})
    )
    print(f"\nТаблицы сохранены в: {DEFAULT_METRICS_DIR}")
    print(f"Диаграмма сохранена в: {DEFAULT_FIGURES_DIR / 'class_distribution.png'}")


if __name__ == "__main__":
    main()
