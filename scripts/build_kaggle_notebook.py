"""Build a self-contained Kaggle notebook using the fixed local lesion split."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_train_efficientnet_b0_kaggle.ipynb"
ASSIGNMENTS_PATH = ROOT / "data" / "processed" / "splits" / "lesion_assignments.csv"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    assignments = base64.b64encode(gzip.compress(ASSIGNMENTS_PATH.read_bytes())).decode("ascii")
    cells = [
        markdown(
            """# HAM10000: обучение EfficientNet-B0

Воспроизводимый эксперимент для курсовой работы. Разбиение выполнено по `lesion_id`, поэтому изображения одного образования не попадают в разные выборки. Тестовая выборка зарезервирована и в этом блокноте не оценивается.
"""
        ),
        code(
            """from pathlib import Path
import base64, csv, gzip, io, json, random, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms import InterpolationMode

SEED = 42
BATCH_SIZE = 64
HEAD_EPOCHS = 3
FINE_TUNE_EPOCHS = 12
PATIENCE = 5
OUTPUT = Path('/kaggle/working/ham10000_efficientnet_b0')
OUTPUT.mkdir(parents=True, exist_ok=True)
CLASS_TO_INDEX = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
INDEX_TO_CLASS = {value: key for key, value in CLASS_TO_INDEX.items()}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch:', torch.__version__, '| device:', DEVICE)
assert DEVICE.type == 'cuda', 'Включите GPU: Settings → Accelerator → GPU'
"""
        ),
        code(
            f"""# Точное разбиение, подготовленное локально с seed=42.
ASSIGNMENTS_B64 = {assignments!r}
assignments = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(ASSIGNMENTS_B64))))

metadata_candidates = list(Path('/kaggle/input').rglob('HAM10000_metadata.csv'))
assert len(metadata_candidates) == 1, f'Ожидался один файл метаданных, найдено: {{metadata_candidates}}'
metadata_path = metadata_candidates[0]
dataset_root = metadata_path.parent
metadata = pd.read_csv(metadata_path)

image_paths = {{path.stem: str(path) for path in dataset_root.rglob('*.jpg')}}
manifest = metadata.merge(assignments[['lesion_id', 'split']], on='lesion_id', validate='many_to_one')
manifest['image_path'] = manifest['image_id'].map(image_paths)
assert manifest['image_path'].notna().all()
assert len(manifest) == 10015
assert manifest.groupby('lesion_id')['split'].nunique().max() == 1
counts = manifest['split'].value_counts()
assert counts.to_dict() == {{'train': 6981, 'validation': 1532, 'test': 1502}}
print('Dataset:', dataset_root)
print(counts)
print(pd.crosstab(manifest['dx'], manifest['split']))
"""
        ),
        code(
            """MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1), interpolation=InterpolationMode.BILINEAR, antialias=True),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20, interpolation=InterpolationMode.BILINEAR, fill=tuple(round(255*x) for x in MEAN)),
    transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.10, hue=.02),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
eval_transform = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BILINEAR, antialias=True),
    transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])

class HamDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, CLASS_TO_INDEX[row.dx]

train_frame = manifest[manifest.split.eq('train')]
validation_frame = manifest[manifest.split.eq('validation')]
test_frame = manifest[manifest.split.eq('test')]  # Reserved; no DataLoader is created.
train_data = HamDataset(train_frame, train_transform)
validation_data = HamDataset(validation_frame, eval_transform)
generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, generator=generator)
validation_loader = DataLoader(validation_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
class_counts = train_frame.dx.value_counts().reindex(CLASS_TO_INDEX)
class_weights = torch.tensor(len(train_frame) / (7 * class_counts.values), dtype=torch.float32, device=DEVICE)
print('Class weights:', dict(zip(CLASS_TO_INDEX, class_weights.cpu().numpy().round(3))))
"""
        ),
        code(
            """model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 7)
model = model.to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

def run_epoch(loader, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if training and frozen: model.features.eval()
    total_loss = correct = count = 0
    actual, predicted = [], []
    started = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward(); optimizer.step()
        guesses = logits.argmax(1)
        total_loss += loss.item() * len(labels); count += len(labels)
        correct += (guesses == labels).sum().item()
        actual.extend(labels.cpu().tolist()); predicted.extend(guesses.cpu().tolist())
    return {'loss': total_loss/count, 'accuracy': correct/count,
            'macro_f1': f1_score(actual, predicted, labels=range(7), average='macro', zero_division=0),
            'seconds': time.perf_counter()-started, 'actual': actual, 'predicted': predicted}

def save_outputs(history, actual, predicted):
    pd.DataFrame(history).to_csv(OUTPUT/'epoch_history.csv', index=False)
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(h.epoch, h.train_loss, label='train'); axes[0].plot(h.epoch, h.validation_loss, label='validation'); axes[0].set_title('Loss')
    axes[1].plot(h.epoch, h.train_accuracy, label='train'); axes[1].plot(h.epoch, h.validation_accuracy, label='validation'); axes[1].set_title('Accuracy')
    axes[2].plot(h.epoch, h.validation_macro_f1, label='validation'); axes[2].set_title('Macro F1')
    for axis in axes: axis.grid(alpha=.25); axis.set_xlabel('Epoch'); axis.legend()
    fig.tight_layout(); fig.savefig(OUTPUT/'learning_curves.png', dpi=250); plt.close(fig)
    matrix = confusion_matrix(actual, predicted, labels=range(7))
    pd.DataFrame(matrix, index=CLASS_TO_INDEX, columns=CLASS_TO_INDEX).to_csv(OUTPUT/'best_validation_confusion_matrix.csv')
    precision, recall, f1, support = precision_recall_fscore_support(actual, predicted, labels=range(7), zero_division=0)
    pd.DataFrame({'class': list(CLASS_TO_INDEX), 'precision': precision, 'recall': recall, 'f1': f1, 'support': support}).to_csv(OUTPUT/'best_validation_by_class.csv', index=False)
"""
        ),
        code(
            """history = []
best_f1, best_epoch, stale = -1.0, 0, 0
stages = [('head', HEAD_EPOCHS), ('fine_tune', FINE_TUNE_EPOCHS)]
started = time.perf_counter()
for stage, epochs in stages:
    frozen = stage == 'head'
    for parameter in model.features.parameters(): parameter.requires_grad = not frozen
    if frozen:
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW([
            {'params': model.features.parameters(), 'lr': 1e-4},
            {'params': model.classifier.parameters(), 'lr': 3e-4}], weight_decay=1e-4)
        stale = 0
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=2)
    for _ in range(epochs):
        epoch = len(history) + 1
        train = run_epoch(train_loader, optimizer, frozen)
        validation = run_epoch(validation_loader)
        scheduler.step(validation['macro_f1'])
        row = {'epoch': epoch, 'stage': stage, 'train_loss': train['loss'], 'validation_loss': validation['loss'],
               'train_accuracy': train['accuracy'], 'validation_accuracy': validation['accuracy'],
               'train_macro_f1': train['macro_f1'], 'validation_macro_f1': validation['macro_f1'],
               'train_seconds': train['seconds'], 'validation_seconds': validation['seconds']}
        history.append(row)
        if validation['macro_f1'] > best_f1:
            best_f1, best_epoch, stale = validation['macro_f1'], epoch, 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'validation_macro_f1': best_f1,
                        'class_order': list(CLASS_TO_INDEX), 'seed': SEED}, OUTPUT/'best_model.pt')
            save_outputs(history, validation['actual'], validation['predicted'])
        else: stale += 1
        print(f"Epoch {epoch:02d} | {stage:9s} | train loss {train['loss']:.4f} | val loss {validation['loss']:.4f} | val acc {validation['accuracy']:.4f} | val macro-F1 {validation['macro_f1']:.4f} | {train['seconds']+validation['seconds']:.0f}s")
        if not frozen and stale >= PATIENCE: break
    if not frozen and stale >= PATIENCE: break

summary = {'best_epoch': best_epoch, 'best_validation_macro_f1': best_f1, 'epochs_completed': len(history),
           'total_seconds': time.perf_counter()-started, 'test_evaluated': False, 'seed': SEED}
(OUTPUT/'training_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print('Saved to:', OUTPUT)
"""
        ),
        markdown(
            """## Что сохранить после выполнения

Скачайте папку `/kaggle/working/ham10000_efficientnet_b0`. Основные материалы для курсовой: `learning_curves.png`, `epoch_history.csv`, `best_validation_by_class.csv`, матрица ошибок и `training_summary.json`. Файл `best_model.pt` содержит лучшую модель. Финальная тестовая оценка выполняется отдельным этапом после выбора модели.
"""
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "kaggle": {"accelerator": "gpu", "dataSources": [{"datasetId": 54339, "sourceId": 104884, "sourceType": "datasetVersion"}]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
