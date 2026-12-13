"""Build a self-contained Kaggle notebook for leakage-safe ISIC 2019 fine-tuning."""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'notebooks/02_finetune_isic2019_kaggle.ipynb'
ASSIGNMENTS = ROOT / 'data/processed/splits/lesion_assignments.csv'


def md(value: str) -> dict:
    return {'cell_type': 'markdown', 'metadata': {}, 'source': value.splitlines(keepends=True)}


def code(value: str) -> dict:
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {},
            'outputs': [], 'source': value.splitlines(keepends=True)}


def main() -> None:
    assignments = base64.b64encode(gzip.compress(ASSIGNMENTS.read_bytes())).decode('ascii')
    cells = [
        md("""# Эксперимент 2: дообучение EfficientNet-B0 на новых данных ISIC 2019

Notebook удаляет все изображения HAM10000 из ISIC 2019, исключает несовместимый класс SCC и делит только новые данные по `lesion_id`. Исходная HAM10000 validation используется для выбора модели. Ранее использованный HAM10000 test не загружается в модель и не оценивается. 20% новых образований ISIC резервируются для единственной итоговой внешней проверки.
"""),
        code("""from pathlib import Path
import base64, gzip, io, json, random, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

SEED = 42
BATCH_SIZE = 64
EPOCHS = 8
PATIENCE = 3
OUTPUT = Path('/kaggle/working/efficientnet_b0_isic2019_finetune')
OUTPUT.mkdir(parents=True, exist_ok=True)
CLASS_TO_INDEX = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
INDEX_TO_CLASS = {value: key for key, value in CLASS_TO_INDEX.items()}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch:', torch.__version__, '| device:', DEVICE)
assert DEVICE.type == 'cuda', 'Включите GPU: Settings → Accelerator → GPU'
"""),
        code(f"""# Восстановление исходного разбиения HAM10000.
ASSIGNMENTS_B64 = {assignments!r}
assignments = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(ASSIGNMENTS_B64))))
ham_metadata_files = list(Path('/kaggle/input').rglob('HAM10000_metadata.csv'))
assert len(ham_metadata_files) == 1, f'Ожидался один HAM10000_metadata.csv: {{ham_metadata_files}}'
ham_meta_path = ham_metadata_files[0]
ham_root = Path('/kaggle/input') / ham_meta_path.relative_to('/kaggle/input').parts[0]
ham = pd.read_csv(ham_meta_path).merge(assignments[['lesion_id', 'split']], on='lesion_id', validate='many_to_one')
ham_images = {{p.stem: str(p) for p in ham_root.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}}
ham['image_path'] = ham.image_id.map(ham_images)
assert len(ham) == 10015 and ham.image_path.notna().all()
assert ham.split.value_counts().to_dict() == {{'train': 6981, 'validation': 1532, 'test': 1502}}

# Поиск официальной таблицы классов ISIC 2019.
gt_candidates = [p for p in Path('/kaggle/input').rglob('*.csv')
                 if '2019' in p.name and 'Training' in p.name and 'GroundTruth' in p.name]
assert len(gt_candidates) == 1, f'Не найден единственный ISIC 2019 Training GroundTruth: {{gt_candidates}}'
gt_path = gt_candidates[0]
isic_root = Path('/kaggle/input') / gt_path.relative_to('/kaggle/input').parts[0]
gt = pd.read_csv(gt_path)
assert len(gt) == 25331 and gt.image.is_unique
label_columns = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
assert set(label_columns).issubset(gt.columns)
assert (gt[label_columns].sum(axis=1) == 1).all()
label_map = {{'MEL':'mel', 'NV':'nv', 'BCC':'bcc', 'AK':'akiec', 'BKL':'bkl', 'DF':'df', 'VASC':'vasc', 'SCC':'scc'}}
gt['dx'] = gt[label_columns].idxmax(axis=1).map(label_map)

meta_candidates = [p for p in isic_root.rglob('*.csv') if '2019' in p.name and 'Training' in p.name and 'Metadata' in p.name]
assert len(meta_candidates) == 1, f'Не найдена единственная ISIC 2019 Training Metadata: {{meta_candidates}}'
isic_meta = pd.read_csv(meta_candidates[0])
assert 'image' in isic_meta and 'lesion_id' in isic_meta
extra = gt.merge(isic_meta[['image', 'lesion_id']], on='image', how='left', validate='one_to_one')

# Критическая защита: удалить ВСЕ HAM10000, включая прежние validation и test.
ham_ids = set(ham.image_id)
extra = extra[~extra.image.isin(ham_ids)].copy()
assert len(extra) == 15316, f'После удаления HAM ожидалось 15316, получено {{len(extra)}}'
extra = extra[extra.dx.ne('scc')].copy()
assert len(extra) == 14885, f'После исключения SCC ожидалось 14885, получено {{len(extra)}}'
extra['lesion_id'] = extra.lesion_id.where(extra.lesion_id.notna(), 'single_' + extra.image)
assert not set(extra.image) & ham_ids
diagnoses_per_lesion = extra.groupby('lesion_id').dx.nunique()
assert diagnoses_per_lesion.max() == 1

isic_images = {{p.stem: str(p) for p in isic_root.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}}
extra['image_path'] = extra.image.map(isic_images)
assert extra.image_path.notna().all(), f'Не найдено изображений: {{extra.image_path.isna().sum()}}'
extra = extra.rename(columns={{'image': 'image_id'}})

# 80/20 по образованиям, со стратификацией классов.
lesions = extra.groupby('lesion_id', as_index=False).agg(dx=('dx','first'))
development_lesions, external_test_lesions = train_test_split(
    lesions, test_size=.20, random_state=SEED, stratify=lesions.dx)
external_train = extra[extra.lesion_id.isin(set(development_lesions.lesion_id))].copy()
external_test = extra[extra.lesion_id.isin(set(external_test_lesions.lesion_id))].copy()
assert not set(external_train.lesion_id) & set(external_test.lesion_id)

ham_train = ham[ham.split.eq('train')][['image_id','lesion_id','dx','image_path']].assign(source='HAM10000')
validation = ham[ham.split.eq('validation')][['image_id','lesion_id','dx','image_path']].assign(source='HAM10000_validation')
external_train = external_train[['image_id','lesion_id','dx','image_path']].assign(source='ISIC2019_new')
external_test = external_test[['image_id','lesion_id','dx','image_path']].assign(source='ISIC2019_external_test')
combined_train = pd.concat([ham_train, external_train], ignore_index=True)
assert not set(combined_train.image_id) & set(validation.image_id)
assert not set(combined_train.image_id) & set(external_test.image_id)
assert not set(validation.image_id) & set(external_test.image_id)

for frame, name in ((combined_train,'combined_train'), (validation,'ham_validation'), (external_test,'new_external_test')):
    frame.to_csv(OUTPUT/f'{{name}}.csv', index=False)
print('ISIC 2019:', isic_root)
print('HAM10000:', ham_root)
print('\\nКоличество изображений:')
print({{'combined_train':len(combined_train), 'validation':len(validation), 'new_external_test':len(external_test)}})
print('\\nРаспределение combined train:')
print(pd.crosstab(combined_train.dx, combined_train.source))
print('\\nНовый внешний test:')
print(external_test.dx.value_counts().reindex(CLASS_TO_INDEX))
"""),
        code("""MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(.75,1.0), ratio=(.9,1.1), interpolation=InterpolationMode.BILINEAR, antialias=True),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(25, interpolation=InterpolationMode.BILINEAR, fill=tuple(round(255*x) for x in MEAN)),
    transforms.ColorJitter(brightness=.20, contrast=.20, saturation=.15, hue=.03),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_transform = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BILINEAR, antialias=True),
    transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class LesionDataset(Dataset):
    def __init__(self, frame, transform): self.frame, self.transform = frame.reset_index(drop=True), transform
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image: tensor = self.transform(image.convert('RGB'))
        return tensor, CLASS_TO_INDEX[row.dx], row.image_id

train_data = LesionDataset(combined_train, train_transform)
validation_data = LesionDataset(validation, eval_transform)
external_test_data = LesionDataset(external_test, eval_transform)
loader_args = dict(batch_size=BATCH_SIZE, num_workers=2, pin_memory=True, persistent_workers=True)
generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
validation_loader = DataLoader(validation_data, shuffle=False, **loader_args)
external_test_loader = DataLoader(external_test_data, shuffle=False, **loader_args)

# Более мягкие sqrt-веса: редкие классы усилены, но меньше, чем в Experiment 1.
counts = combined_train.dx.value_counts().reindex(CLASS_TO_INDEX)
raw_weights = np.sqrt(len(combined_train) / (7 * counts.to_numpy()))
raw_weights = raw_weights / raw_weights.mean()
class_weights = torch.tensor(raw_weights, dtype=torch.float32, device=DEVICE)
print('Class counts:', counts.to_dict())
print('Sqrt class weights:', dict(zip(CLASS_TO_INDEX, raw_weights.round(3))))
"""),
        code("""checkpoint_candidates = list(Path('/kaggle/input').rglob('best_model.pt'))
assert len(checkpoint_candidates) == 1, f'Добавьте один исходный best_model.pt: {checkpoint_candidates}'
checkpoint_path = checkpoint_candidates[0]
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
assert checkpoint['class_order'] == list(CLASS_TO_INDEX) and checkpoint['epoch'] == 12
model = efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 7)
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
model = model.to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)
print('Loaded:', checkpoint_path, '| epoch:', checkpoint['epoch'])

def evaluate(loader, description):
    model.eval(); actual, predicted, probabilities, ids = [], [], [], []
    total_loss = 0
    with torch.inference_mode():
        for images, labels, image_ids in tqdm(loader, desc=description, leave=True):
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            logits = model(images); probs = logits.softmax(1); guesses = probs.argmax(1)
            total_loss += criterion(logits, labels).item() * len(labels)
            actual.extend(labels.cpu().tolist()); predicted.extend(guesses.cpu().tolist())
            probabilities.append(probs.cpu().numpy()); ids.extend(image_ids)
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    p, r, f, support = precision_recall_fscore_support(actual, predicted, labels=range(7), zero_division=0)
    matrix = confusion_matrix(actual,predicted,labels=range(7))
    specificity = []
    for i in range(7):
        tp = matrix[i,i]; fn = matrix[i].sum()-tp; fp = matrix[:,i].sum()-tp
        tn = matrix.sum()-tp-fn-fp; specificity.append(tn/(tn+fp))
    summary = {'loss': total_loss/len(actual), 'accuracy': accuracy_score(actual,predicted),
               'macro_f1': f.mean(), 'balanced_accuracy': r.mean(), 'mel_recall': r[CLASS_TO_INDEX['mel']]}
    details = pd.DataFrame({'class':list(CLASS_TO_INDEX), 'support':support,
                            'precision':p, 'recall':r, 'specificity':specificity, 'f1':f})
    return summary, details, matrix, np.concatenate(probabilities), ids

baseline_validation, _, _, _, _ = evaluate(validation_loader, 'Baseline validation')
baseline_external, baseline_external_classes, baseline_external_matrix, _, _ = evaluate(external_test_loader, 'Baseline external test')
print('Baseline validation:', baseline_validation)
print('Baseline external test:', baseline_external)
"""),
        code("""# Все слои дообучаются с малой скоростью; classifier меняется чуть быстрее.
optimizer = torch.optim.AdamW([
    {'params':model.features.parameters(), 'lr':3e-5},
    {'params':model.classifier.parameters(), 'lr':1e-4}], weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=1)
history, best_f1, best_epoch, stale = [], -1.0, 0, 0
training_started = time.perf_counter()
for epoch in range(1, EPOCHS+1):
    epoch_started = time.perf_counter()
    model.train(); total_loss = correct = seen = 0; actual_train = []; predicted_train = []
    progress = tqdm(train_loader, desc=f'Обучение {epoch}/{EPOCHS}', leave=True)
    for images, labels, _ in progress:
        images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True); logits = model(images); loss = criterion(logits,labels)
        loss.backward(); optimizer.step(); guesses = logits.argmax(1)
        total_loss += loss.item()*len(labels); seen += len(labels); correct += (guesses==labels).sum().item()
        actual_train.extend(labels.cpu().tolist()); predicted_train.extend(guesses.cpu().tolist())
        progress.set_postfix(loss=f'{total_loss/seen:.4f}', accuracy=f'{correct/seen:.4f}')
    train_f1 = precision_recall_fscore_support(actual_train,predicted_train,labels=range(7),average='macro',zero_division=0)[2]
    val, val_classes, val_matrix, _, _ = evaluate(validation_loader, f'Валидация {epoch}/{EPOCHS}')
    scheduler.step(val['macro_f1'])
    epoch_seconds = time.perf_counter() - epoch_started
    elapsed_seconds = time.perf_counter() - training_started
    row = {'epoch':epoch, 'train_loss':total_loss/seen, 'train_accuracy':correct/seen,
           'train_macro_f1':train_f1, 'validation_loss':val['loss'],
           'validation_accuracy':val['accuracy'], 'validation_macro_f1':val['macro_f1'],
           'validation_balanced_accuracy':val['balanced_accuracy'], 'validation_mel_recall':val['mel_recall'],
           'epoch_seconds':epoch_seconds, 'elapsed_seconds':elapsed_seconds,
           'backbone_lr':optimizer.param_groups[0]['lr'], 'classifier_lr':optimizer.param_groups[1]['lr']}
    history.append(row); pd.DataFrame(history).to_csv(OUTPUT/'epoch_history.csv',index=False)
    if val['macro_f1'] > best_f1:
        best_f1, best_epoch, stale = val['macro_f1'], epoch, 0
        torch.save({'model_state_dict':model.state_dict(), 'epoch':int(epoch),
                    'validation_macro_f1':float(best_f1), 'validation_mel_recall':float(val['mel_recall']),
                    'class_order':list(CLASS_TO_INDEX), 'seed':SEED}, OUTPUT/'best_model_isic2019.pt')
        val_classes.to_csv(OUTPUT/'best_validation_metrics_by_class.csv',index=False)
        pd.DataFrame(val_matrix,index=CLASS_TO_INDEX,columns=CLASS_TO_INDEX).to_csv(OUTPUT/'best_validation_confusion_matrix.csv')
    else: stale += 1
    print(f"Epoch {epoch:02d}/{EPOCHS} | {epoch_seconds:.0f}s | total {elapsed_seconds/60:.1f} min\\n"
          f"  train: loss {row['train_loss']:.4f} | acc {row['train_accuracy']:.4f} | macro-F1 {train_f1:.4f}\\n"
          f"  val:   loss {val['loss']:.4f} | acc {val['accuracy']:.4f} | macro-F1 {val['macro_f1']:.4f} | "
          f"balanced acc {val['balanced_accuracy']:.4f} | mel recall {val['mel_recall']:.4f}\\n"
          f"  lr: backbone {row['backbone_lr']:.2e} | classifier {row['classifier_lr']:.2e} | best epoch {best_epoch}")
    if stale >= PATIENCE:
        print('Early stopping'); break

h = pd.DataFrame(history)
fig, axes = plt.subplots(1,3,figsize=(15,4.5))
axes[0].plot(h.epoch,h.train_loss,label='train'); axes[0].plot(h.epoch,h.validation_loss,label='validation'); axes[0].set_title('Loss')
axes[1].plot(h.epoch,h.train_accuracy,label='train'); axes[1].plot(h.epoch,h.validation_accuracy,label='validation'); axes[1].set_title('Accuracy')
axes[2].plot(h.epoch,h.validation_macro_f1,label='macro-F1'); axes[2].plot(h.epoch,h.validation_mel_recall,label='mel recall'); axes[2].set_title('Validation')
for axis in axes: axis.set_xlabel('Epoch'); axis.grid(alpha=.2); axis.legend()
fig.tight_layout(); fig.savefig(OUTPUT/'learning_curves.png',dpi=250); plt.close(fig)
"""),
        code("""# Единственная итоговая проверка на новом внешнем test после выбора модели.
best = torch.load(OUTPUT/'best_model_isic2019.pt', map_location=DEVICE, weights_only=True)
model.load_state_dict(best['model_state_dict']); model.eval()
improved_external, improved_classes, improved_matrix, probabilities, image_ids = evaluate(external_test_loader, 'Improved external test')
comparison = {'baseline_checkpoint_epoch':int(checkpoint['epoch']),
              'new_best_epoch':int(best['epoch']),
              'selection_dataset':'original HAM10000 validation',
              'final_evaluation_dataset':'20% lesion-grouped non-HAM ISIC 2019 data',
              'old_ham_test_reused':False,
              'baseline_validation':baseline_validation,
              'baseline_external_test':baseline_external,
              'improved_external_test':improved_external}
(OUTPUT/'comparison_summary.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
baseline_external_classes.assign(model='baseline').to_csv(OUTPUT/'baseline_external_metrics_by_class.csv',index=False)
improved_classes.assign(model='improved').to_csv(OUTPUT/'improved_external_metrics_by_class.csv',index=False)
pd.DataFrame(improved_matrix,index=CLASS_TO_INDEX,columns=CLASS_TO_INDEX).to_csv(OUTPUT/'improved_external_confusion_matrix.csv')
prediction_table = external_test[['image_id','lesion_id','dx']].copy().reset_index(drop=True)
assert prediction_table.image_id.tolist() == image_ids
prediction_table['predicted_class'] = np.asarray(list(CLASS_TO_INDEX))[probabilities.argmax(1)]
for i, name in enumerate(CLASS_TO_INDEX): prediction_table[f'score_{name}'] = probabilities[:,i]
prediction_table.to_csv(OUTPUT/'improved_external_predictions.csv',index=False)

# Наглядное сравнение чувствительности и специфичности до и после дообучения.
fig, axes = plt.subplots(1,2,figsize=(15,5.5))
x = np.arange(7); width = .36
for axis, metric, title in ((axes[0],'recall','Чувствительность'),(axes[1],'specificity','Специфичность')):
    old = baseline_external_classes[metric].to_numpy()*100
    new = improved_classes[metric].to_numpy()*100
    axis.bar(x-width/2,old,width,label='Experiment 1'); axis.bar(x+width/2,new,width,label='Experiment 2')
    axis.set_xticks(x,list(CLASS_TO_INDEX)); axis.set_ylim(0,105); axis.set_ylabel('%')
    axis.set_title(title); axis.grid(axis='y',alpha=.2); axis.legend()
fig.suptitle('Новый внешний ISIC 2019 test: сравнение моделей')
fig.tight_layout(); fig.savefig(OUTPUT/'external_sensitivity_specificity_comparison.png',dpi=250); plt.close(fig)
print(json.dumps(comparison,indent=2))
print('\\nImproved external metrics by class:')
print(improved_classes.to_string(index=False))
print('\\nSaved to:', OUTPUT)
"""),
        md("""## После выполнения

Скачайте `/kaggle/working/efficientnet_b0_isic2019_finetune`. Главные файлы: `comparison_summary.json`, `epoch_history.csv`, `learning_curves.png`, `best_model_isic2019.pt`, таблицы метрик по классам и манифесты трёх выборок.
""")
    ]
    notebook = {'cells': cells, 'metadata': {
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python','version':'3'},
        'kaggle': {'accelerator':'gpu'}}, 'nbformat':4, 'nbformat_minor':5}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(OUTPUT)


if __name__ == '__main__':
    main()
