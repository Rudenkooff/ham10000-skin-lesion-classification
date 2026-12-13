from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "02_finetune_isic2019_kaggle.ipynb"
OUTPUT = ROOT / "notebooks" / "03_finetune_isic2019_calibrated_kaggle.ipynb"


def lines(text: str):
    return text.splitlines(keepends=True)


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    assignment_cell = "".join(source["cells"][2]["source"])
    data_prefix = assignment_cell.split("# 80/20 по образованиям, со стратификацией классов.")[0]

    cells = []
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": lines(
                """# Эксперимент 3: дообучение и независимая калибровка порогов

ISIC 2019 делится **по `lesion_id`** на четыре непересекающиеся части: обучение 60%, model validation 15%, calibration 15% и финальный test 10%. Порог каждого класса выбирается только на calibration: максимальный порог при чувствительности не ниже 85%. Финальный test используется один раз после фиксации модели и порогов.
"""
            ),
        }
    )

    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(
                """from pathlib import Path
import base64, csv, gzip, io, json, math, random, shutil, time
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
TARGET_RECALL = 0.85
OUTPUT = Path('/kaggle/working/efficientnet_b0_isic2019_calibrated')
OUTPUT.mkdir(parents=True, exist_ok=True)
CLASS_TO_INDEX = {'akiec':0, 'bcc':1, 'bkl':2, 'df':3, 'mel':4, 'nv':5, 'vasc':6}
INDEX_TO_CLASS = {value:key for key,value in CLASS_TO_INDEX.items()}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch:', torch.__version__, '| device:', DEVICE)
assert DEVICE.type == 'cuda', 'Включите GPU: Settings → Accelerator → GPU'
"""
            ),
        }
    )

    split_code = data_prefix + """# Четыре независимые группы ISIC 2019: 60/15/15/10 по образованиям.
lesions = extra.groupby('lesion_id', as_index=False).agg(dx=('dx','first'))
train_lesions, rest_lesions = train_test_split(
    lesions, test_size=.40, random_state=SEED, stratify=lesions.dx)
validation_lesions, calibration_test_lesions = train_test_split(
    rest_lesions, test_size=.625, random_state=SEED, stratify=rest_lesions.dx)
calibration_lesions, final_test_lesions = train_test_split(
    calibration_test_lesions, test_size=.40, random_state=SEED, stratify=calibration_test_lesions.dx)

sets = {
    'isic_train': set(train_lesions.lesion_id),
    'isic_validation': set(validation_lesions.lesion_id),
    'isic_calibration': set(calibration_lesions.lesion_id),
    'isic_final_test': set(final_test_lesions.lesion_id),
}
names = list(sets)
for i, left in enumerate(names):
    for right in names[i+1:]:
        assert not sets[left] & sets[right], f'Пересечение {left} и {right}'

isic_train = extra[extra.lesion_id.isin(sets['isic_train'])].copy()
isic_validation = extra[extra.lesion_id.isin(sets['isic_validation'])].copy()
isic_calibration = extra[extra.lesion_id.isin(sets['isic_calibration'])].copy()
isic_final_test = extra[extra.lesion_id.isin(sets['isic_final_test'])].copy()

ham_train = ham[ham.split.eq('train')][['image_id','lesion_id','dx','image_path']].assign(source='HAM10000')
ham_validation = ham[ham.split.eq('validation')][['image_id','lesion_id','dx','image_path']].assign(source='HAM10000_validation')
isic_train = isic_train[['image_id','lesion_id','dx','image_path']].assign(source='ISIC2019_train')
isic_validation = isic_validation[['image_id','lesion_id','dx','image_path']].assign(source='ISIC2019_validation')
isic_calibration = isic_calibration[['image_id','lesion_id','dx','image_path']].assign(source='ISIC2019_calibration')
isic_final_test = isic_final_test[['image_id','lesion_id','dx','image_path']].assign(source='ISIC2019_final_test')
combined_train = pd.concat([ham_train, isic_train], ignore_index=True)

all_frames = {
    'combined_train': combined_train,
    'isic_validation': isic_validation,
    'isic_calibration': isic_calibration,
    'isic_final_test': isic_final_test,
    'ham_validation_reference': ham_validation,
}
for name, frame in all_frames.items():
    frame.to_csv(OUTPUT/f'{name}.csv', index=False)
for left, left_frame in all_frames.items():
    for right, right_frame in all_frames.items():
        if left < right:
            assert not set(left_frame.image_id) & set(right_frame.image_id), f'Image leakage: {left}, {right}'

print('ISIC 2019:', isic_root)
print('HAM10000:', ham_root)
print('\\nРазмеры выборок:')
print({name:len(frame) for name,frame in all_frames.items()})
print('\\nРаспределение ISIC-классов:')
print(pd.DataFrame({name:frame.dx.value_counts() for name,frame in all_frames.items() if name.startswith('isic_')}).fillna(0).astype(int))
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines(split_code)})

    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(
                """MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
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

loader_args = dict(batch_size=BATCH_SIZE, num_workers=2, pin_memory=True, persistent_workers=True)
generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(LesionDataset(combined_train,train_transform),shuffle=True,generator=generator,**loader_args)
validation_loader = DataLoader(LesionDataset(isic_validation,eval_transform),shuffle=False,**loader_args)
calibration_loader = DataLoader(LesionDataset(isic_calibration,eval_transform),shuffle=False,**loader_args)
final_test_loader = DataLoader(LesionDataset(isic_final_test,eval_transform),shuffle=False,**loader_args)
ham_validation_loader = DataLoader(LesionDataset(ham_validation,eval_transform),shuffle=False,**loader_args)

counts = combined_train.dx.value_counts().reindex(CLASS_TO_INDEX)
raw_weights = np.sqrt(len(combined_train)/(len(CLASS_TO_INDEX)*counts.to_numpy()))
raw_weights = raw_weights/raw_weights.mean()
class_weights = torch.tensor(raw_weights,dtype=torch.float32,device=DEVICE)
print('Class counts:', counts.to_dict())
print('Sqrt class weights:', dict(zip(CLASS_TO_INDEX,raw_weights.round(3))))
"""
            ),
        }
    )

    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(
                """checkpoint_candidates = list(Path('/kaggle/input').rglob('best_model.pt'))
assert len(checkpoint_candidates) == 1, f'Добавьте один исходный best_model.pt: {checkpoint_candidates}'
checkpoint_path = checkpoint_candidates[0]
baseline_checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
assert baseline_checkpoint['class_order'] == list(CLASS_TO_INDEX) and baseline_checkpoint['epoch'] == 12

def new_model(state_dict):
    result = efficientnet_b0(weights=None)
    result.classifier[1] = nn.Linear(result.classifier[1].in_features,7)
    result.load_state_dict(state_dict,strict=True)
    return result.to(DEVICE)

model = new_model(baseline_checkpoint['model_state_dict'])
criterion = nn.CrossEntropyLoss(weight=class_weights)

def evaluate(target_model, loader, description):
    target_model.eval(); actual,predicted,probabilities,ids=[],[],[],[]; total_loss=0
    with torch.inference_mode():
        for images,labels,image_ids in tqdm(loader,desc=description,leave=True):
            images,labels=images.to(DEVICE,non_blocking=True),labels.to(DEVICE,non_blocking=True)
            logits=target_model(images); probs=logits.softmax(1); guesses=probs.argmax(1)
            total_loss += criterion(logits,labels).item()*len(labels)
            actual.extend(labels.cpu().tolist()); predicted.extend(guesses.cpu().tolist())
            probabilities.append(probs.cpu().numpy()); ids.extend(image_ids)
    actual,predicted=np.asarray(actual),np.asarray(predicted)
    p,r,f,support=precision_recall_fscore_support(actual,predicted,labels=range(7),zero_division=0)
    matrix=confusion_matrix(actual,predicted,labels=range(7))
    specificity=[]
    for i in range(7):
        tp=matrix[i,i]; fn=matrix[i].sum()-tp; fp=matrix[:,i].sum()-tp; tn=matrix.sum()-tp-fn-fp
        specificity.append(tn/(tn+fp))
    summary={'loss':total_loss/len(actual),'accuracy':accuracy_score(actual,predicted),
             'macro_f1':f.mean(),'balanced_accuracy':r.mean(),'mel_recall':r[CLASS_TO_INDEX['mel']]}
    details=pd.DataFrame({'class':list(CLASS_TO_INDEX),'support':support,'precision':p,'recall':r,'specificity':specificity,'f1':f})
    return summary,details,matrix,np.concatenate(probabilities),ids,actual

print('Loaded baseline:',checkpoint_path,'| epoch:',baseline_checkpoint['epoch'])
"""
            ),
        }
    )

    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(
                """optimizer=torch.optim.AdamW([
    {'params':model.features.parameters(),'lr':3e-5},
    {'params':model.classifier.parameters(),'lr':1e-4}],weight_decay=1e-4)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=1)
history=[]; best_f1=-1.0; best_epoch=0; stale=0; training_started=time.perf_counter()
for epoch in range(1,EPOCHS+1):
    epoch_started=time.perf_counter(); model.train(); total_loss=correct=seen=0; actual_train=[]; predicted_train=[]
    progress=tqdm(train_loader,desc=f'Обучение {epoch}/{EPOCHS}',leave=True)
    for images,labels,_ in progress:
        images,labels=images.to(DEVICE,non_blocking=True),labels.to(DEVICE,non_blocking=True)
        optimizer.zero_grad(set_to_none=True); logits=model(images); loss=criterion(logits,labels)
        loss.backward(); optimizer.step(); guesses=logits.argmax(1)
        total_loss+=loss.item()*len(labels); seen+=len(labels); correct+=(guesses==labels).sum().item()
        actual_train.extend(labels.cpu().tolist()); predicted_train.extend(guesses.cpu().tolist())
        progress.set_postfix(loss=f'{total_loss/seen:.4f}',accuracy=f'{correct/seen:.4f}')
    train_f1=precision_recall_fscore_support(actual_train,predicted_train,labels=range(7),average='macro',zero_division=0)[2]
    val,val_classes,val_matrix,_,_,_=evaluate(model,validation_loader,f'ISIC validation {epoch}/{EPOCHS}')
    scheduler.step(val['macro_f1']); epoch_seconds=time.perf_counter()-epoch_started; elapsed=time.perf_counter()-training_started
    row={'epoch':epoch,'train_loss':total_loss/seen,'train_accuracy':correct/seen,'train_macro_f1':train_f1,
         'validation_loss':val['loss'],'validation_accuracy':val['accuracy'],'validation_macro_f1':val['macro_f1'],
         'validation_balanced_accuracy':val['balanced_accuracy'],'validation_mel_recall':val['mel_recall'],
         'epoch_seconds':epoch_seconds,'elapsed_seconds':elapsed,
         'backbone_lr':optimizer.param_groups[0]['lr'],'classifier_lr':optimizer.param_groups[1]['lr']}
    history.append(row); pd.DataFrame(history).to_csv(OUTPUT/'epoch_history.csv',index=False)
    if val['macro_f1']>best_f1:
        best_f1=float(val['macro_f1']); best_epoch=int(epoch); stale=0
        torch.save({'model_state_dict':model.state_dict(),'epoch':best_epoch,'validation_macro_f1':best_f1,
                    'validation_mel_recall':float(val['mel_recall']),'class_order':list(CLASS_TO_INDEX),'seed':SEED},
                   OUTPUT/'best_model_isic2019_calibrated.pt')
        val_classes.to_csv(OUTPUT/'best_isic_validation_metrics_by_class.csv',index=False)
        pd.DataFrame(val_matrix,index=CLASS_TO_INDEX,columns=CLASS_TO_INDEX).to_csv(OUTPUT/'best_isic_validation_confusion_matrix.csv')
    else: stale+=1
    print(f"Epoch {epoch:02d}/{EPOCHS} | {epoch_seconds:.0f}s | total {elapsed/60:.1f} min\\n"
          f"  train: loss {row['train_loss']:.4f} | acc {row['train_accuracy']:.4f} | macro-F1 {train_f1:.4f}\\n"
          f"  val:   loss {val['loss']:.4f} | acc {val['accuracy']:.4f} | macro-F1 {val['macro_f1']:.4f} | "
          f"balanced acc {val['balanced_accuracy']:.4f} | mel recall {val['mel_recall']:.4f}\\n"
          f"  best epoch {best_epoch}")
    if stale>=PATIENCE:
        print('Early stopping'); break

h=pd.DataFrame(history)
fig,axes=plt.subplots(1,3,figsize=(15,4.5))
axes[0].plot(h.epoch,h.train_loss,label='train'); axes[0].plot(h.epoch,h.validation_loss,label='validation'); axes[0].set_title('Loss')
axes[1].plot(h.epoch,h.train_accuracy,label='train'); axes[1].plot(h.epoch,h.validation_accuracy,label='validation'); axes[1].set_title('Accuracy')
axes[2].plot(h.epoch,h.validation_macro_f1,label='macro-F1'); axes[2].plot(h.epoch,h.validation_mel_recall,label='mel recall'); axes[2].set_title('ISIC validation')
for axis in axes: axis.set_xlabel('Epoch'); axis.grid(alpha=.2); axis.legend()
fig.tight_layout(); fig.savefig(OUTPUT/'learning_curves.png',dpi=250); plt.close(fig)
"""
            ),
        }
    )

    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(
                """# Модель зафиксирована. Теперь calibration выбирает пороги, затем final test используется один раз.
best=torch.load(OUTPUT/'best_model_isic2019_calibrated.pt',map_location=DEVICE,weights_only=True)
model.load_state_dict(best['model_state_dict']); model.eval()
cal_summary,cal_classes,cal_matrix,cal_probs,cal_ids,cal_actual=evaluate(model,calibration_loader,'Calibration')

def binary_metrics(actual,score,threshold):
    predicted=score>=threshold; tp=int(np.sum(predicted & actual)); fn=int(np.sum(~predicted & actual))
    fp=int(np.sum(predicted & ~actual)); tn=int(np.sum(~predicted & ~actual))
    recall=tp/(tp+fn); specificity=tn/(tn+fp); precision=tp/(tp+fp) if tp+fp else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {'threshold':float(threshold),'support':tp+fn,'tp':tp,'fn':fn,'fp':fp,'tn':tn,
            'sensitivity':recall,'specificity':specificity,'precision':precision,'f1':f1}

def threshold_for_recall(actual,score,target):
    positive_scores=np.sort(score[actual])[::-1]; required=math.ceil(target*len(positive_scores))
    return float(positive_scores[required-1])

threshold_rows=[]
for index,name in enumerate(CLASS_TO_INDEX):
    actual=cal_actual==index; threshold=threshold_for_recall(actual,cal_probs[:,index],TARGET_RECALL)
    threshold_rows.append({'class':name,**binary_metrics(actual,cal_probs[:,index],threshold)})
thresholds=pd.DataFrame(threshold_rows)
thresholds.to_csv(OUTPUT/'class_thresholds_calibration.csv',index=False)

# Только теперь оцениваем обе модели на final test.
improved_summary,improved_classes,improved_matrix,test_probs,test_ids,test_actual=evaluate(model,final_test_loader,'Improved final test')
baseline_model=new_model(baseline_checkpoint['model_state_dict'])
baseline_summary,baseline_classes,baseline_matrix,_,_,_=evaluate(baseline_model,final_test_loader,'Baseline final test')
del baseline_model

fixed_rows=[]; threshold_lookup=thresholds.set_index('class').threshold.to_dict()
for index,name in enumerate(CLASS_TO_INDEX):
    fixed_rows.append({'class':name,**binary_metrics(test_actual==index,test_probs[:,index],threshold_lookup[name])})
fixed_test=pd.DataFrame(fixed_rows)
fixed_test.to_csv(OUTPUT/'fixed_thresholds_final_test.csv',index=False)
improved_classes.to_csv(OUTPUT/'improved_argmax_final_metrics_by_class.csv',index=False)
baseline_classes.to_csv(OUTPUT/'baseline_argmax_final_metrics_by_class.csv',index=False)
pd.DataFrame(improved_matrix,index=CLASS_TO_INDEX,columns=CLASS_TO_INDEX).to_csv(OUTPUT/'improved_argmax_final_confusion_matrix.csv')

predictions=isic_final_test[['image_id','lesion_id','dx']].copy().reset_index(drop=True)
assert predictions.image_id.tolist()==test_ids
for index,name in enumerate(CLASS_TO_INDEX): predictions[f'score_{name}']=test_probs[:,index]
predictions.to_csv(OUTPUT/'final_test_probabilities.csv',index=False)

comparison={'best_epoch':best_epoch,'selection_dataset':'ISIC validation','calibration_dataset':'disjoint ISIC calibration',
            'final_evaluation_dataset':'disjoint ISIC final test','target_sensitivity':TARGET_RECALL,
            'baseline_final_test':baseline_summary,'improved_final_test':improved_summary}
(OUTPUT/'comparison_summary.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')

fig,axes=plt.subplots(1,2,figsize=(15,5.5)); x=np.arange(7); width=.36
for axis,table,title in ((axes[0],thresholds,'Calibration: выбранные пороги'),(axes[1],fixed_test,'Final test: фиксированные пороги')):
    first=axis.bar(x-width/2,table.sensitivity*100,width,label='Чувствительность',color='#E68635')
    second=axis.bar(x+width/2,table.specificity*100,width,label='Специфичность',color='#3A9D78')
    axis.axhspan(85,90,color='#2878B5',alpha=.10,label='Цель 85–90%'); axis.set_xticks(x,list(CLASS_TO_INDEX))
    axis.set_ylim(0,108); axis.set_ylabel('%'); axis.set_title(title); axis.grid(axis='y',alpha=.2)
    axis.bar_label(first,fmt='%.1f',padding=2,fontsize=8,rotation=90); axis.bar_label(second,fmt='%.1f',padding=2,fontsize=8,rotation=90)
    axis.legend(frameon=False,fontsize=8,ncol=3,loc='lower center')
fig.suptitle('Независимая калибровка классовых порогов',fontweight='bold')
fig.tight_layout(); fig.savefig(OUTPUT/'calibration_vs_final_thresholds.png',dpi=250); plt.close(fig)

print(json.dumps(comparison,indent=2))
print('\\nCALIBRATION THRESHOLDS\\n',thresholds.to_string(index=False))
print('\\nFINAL TEST WITH FIXED THRESHOLDS\\n',fixed_test.to_string(index=False))
archive=shutil.make_archive('/kaggle/working/efficientnet_b0_isic2019_calibrated','zip',OUTPUT)
print('\\nSaved to:',OUTPUT); print('Archive:',archive)
"""
            ),
        }
    )

    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": lines(
                """## После выполнения

Скачайте `/kaggle/working/efficientnet_b0_isic2019_calibrated.zip`. Архив содержит лучшую модель, историю эпох, пороги, результаты calibration и единственной финальной проверки.
"""
            ),
        }
    )

    notebook = {
        "cells": cells,
        "metadata": source["metadata"],
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
