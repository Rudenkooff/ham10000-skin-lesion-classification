"""Evaluate the frozen Kaggle checkpoint once on the held-out test manifest."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
import sklearn
import yaml
from sklearn.metrics import (accuracy_score, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve)
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import Ham10000Dataset, CLASS_TO_INDEX
from src.data.transforms import build_eval_transform


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def calculate_metrics(actual, probabilities):
    labels = np.arange(len(CLASS_TO_INDEX))
    predicted = probabilities.argmax(axis=1)
    matrix = confusion_matrix(actual, predicted, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0)
    rows = []
    for i, code in enumerate(CLASS_TO_INDEX):
        tp = int(matrix[i, i])
        fn = int(matrix[i].sum() - tp)
        fp = int(matrix[:, i].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        rows.append(dict(class_code=code, support=int(support[i]), tp=tp, fn=fn,
            fp=fp, tn=tn, precision=float(precision[i]), recall=float(recall[i]),
            specificity=tn / (tn + fp), f1=float(f1[i]),
            roc_auc_ovr=float(roc_auc_score(actual == i, probabilities[:, i]))))
    summary = {'accuracy': float(accuracy_score(actual, predicted))}
    for average in ('macro', 'weighted', 'micro'):
        p, r, f, _ = precision_recall_fscore_support(
            actual, predicted, labels=labels, average=average, zero_division=0)
        summary.update({f'{average}_precision': float(p),
                        f'{average}_recall': float(r), f'{average}_f1': float(f)})
    summary['balanced_accuracy'] = float(recall.mean())
    summary['macro_roc_auc_ovr'] = float(np.mean([r['roc_auc_ovr'] for r in rows]))
    summary['weighted_roc_auc_ovr'] = float(np.average(
        [r['roc_auc_ovr'] for r in rows], weights=support))
    return summary, pd.DataFrame(rows), matrix


def save_figures(actual, probabilities, matrix, per_class, output):
    names = list(CLASS_TO_INDEX)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, values, title, normalized in (
        (axes[0], matrix, 'Тест: количество изображений', False),
        (axes[1], matrix / matrix.sum(axis=1, keepdims=True), 'Тест: доля внутри истинного класса', True)):
        axis.imshow(values, cmap='Blues', vmin=0, vmax=1 if normalized else None)
        axis.set_xticks(range(7), names, rotation=45, ha='right')
        axis.set_yticks(range(7), names)
        axis.set_xlabel('Предсказанный класс'); axis.set_ylabel('Истинный класс')
        axis.set_title(title)
        for i in range(7):
            for j in range(7):
                axis.text(j, i, f'{values[i,j]:.1%}' if normalized else str(values[i,j]),
                    ha='center', va='center', fontsize=8,
                    color='white' if values[i,j] > values.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(output / 'test_confusion_matrix.png', dpi=250); plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(actual == i, probabilities[:, i])
        axis.plot(fpr, tpr, label=f'{name}: AUC={per_class.iloc[i].roc_auc_ovr:.3f}')
    axis.plot([0, 1], [0, 1], '--', color='gray')
    axis.set(xlabel='Доля ложноположительных ответов', ylabel='Чувствительность',
        title='ROC-кривые на тестовой выборке: класс против остальных')
    axis.legend(); axis.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output / 'test_roc_curves.png', dpi=250); plt.close(fig)


def main():
    output = ROOT / 'reports' / 'test_evaluation'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'test_summary.json').exists():
        raise FileExistsError('Test evaluation already exists; preserve the original result.')
    checkpoint_path = ROOT / 'models/model_1_baseline/model_1_baseline.pt'
    config_path = ROOT / 'configs/data.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    frames = {name: pd.read_csv(ROOT / path) for name, path in config['manifests'].items()}
    test = frames['test']
    assert len(test) == 1502 and test.image_id.is_unique
    assert set(test.dx) == set(CLASS_TO_INDEX)
    for split in ('train', 'validation'):
        for column in ('lesion_id', 'image_id'):
            assert not set(test[column]) & set(frames[split][column]), f'Leakage: {split}/{column}'
    checkpoint_hash = sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert checkpoint['class_order'] == list(CLASS_TO_INDEX)
    assert checkpoint['epoch'] == 12
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 7)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    dataset = Ham10000Dataset(config['manifests']['test'], ROOT,
        transform=build_eval_transform(config), expected_split='test')
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    predictions, actual, image_ids = [], [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for number, batch in enumerate(loader, 1):
            predictions.append(model(batch['image']).softmax(dim=1).numpy())
            actual.extend(batch['label'].tolist())
            image_ids.extend(batch['image_id'])
            if number % 10 == 0 or number == len(loader):
                print(f'Test: {number}/{len(loader)} batches', flush=True)
    probabilities = np.concatenate(predictions)
    actual = np.asarray(actual)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    assert image_ids == test.image_id.tolist()
    summary, per_class, matrix = calculate_metrics(actual, probabilities)
    assert matrix.sum() == len(test)
    assert sha256(checkpoint_path) == checkpoint_hash
    summary.update({'test_images': len(test), 'test_lesions': int(test.lesion_id.nunique()),
        'correct_images': int(np.trace(matrix)), 'checkpoint_epoch': int(checkpoint['epoch']),
        'checkpoint_sha256': checkpoint_hash,
        'test_manifest_sha256': sha256(ROOT / config['manifests']['test']),
        'data_config_sha256': sha256(config_path),
        'evaluation_seconds': time.perf_counter()-started, 'device': 'cpu',
        'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__,
        'sklearn_version': sklearn.__version__,
        'decision_rule': 'argmax of seven softmax scores; no test threshold tuning',
        'evaluation_unit': 'image; several images may belong to the same lesion',
        'preprocessing': str(build_eval_transform(config))})
    table = test[['image_id', 'lesion_id', 'dx']].copy()
    table['predicted_class'] = np.asarray(list(CLASS_TO_INDEX))[probabilities.argmax(axis=1)]
    table['correct'] = table.dx == table.predicted_class
    for i, code in enumerate(CLASS_TO_INDEX):
        table[f'score_{code}'] = probabilities[:, i]
    table.to_csv(output / 'test_predictions.csv', index=False, encoding='utf-8-sig')
    per_class.to_csv(output / 'test_metrics_by_class.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(matrix, index=CLASS_TO_INDEX, columns=CLASS_TO_INDEX).to_csv(
        output / 'test_confusion_matrix.csv', encoding='utf-8-sig')
    save_figures(actual, probabilities, matrix, per_class, output)
    (output / 'test_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(per_class.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
