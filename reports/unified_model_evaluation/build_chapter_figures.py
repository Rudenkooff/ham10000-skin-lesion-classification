from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CODES=['akiec','bcc','bkl','df','mel','nv','vasc']
BLUE='#2864A0'; GREEN='#26846C'; INK='#243346'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CED6DF','text.color':INK,'axes.labelcolor':INK,'svg.fonttype':'none'})
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=260,facecolor='white')
    plt.close(fig)
titles=['Модель 1 · исходная','Модель 2 · дообученная','Модель 3 · с порогами']
datasets=['HAM10000 · n = 1502','ISIC 2019 · n = 2981','ISIC 2019 · n = 1490']
fig,axs=plt.subplots(1,3,figsize=(11.8,4.5),sharey=True)
fig.subplots_adjust(left=.09,right=.98,top=.78,bottom=.18,wspace=.20)
for i,ax in enumerate(axs):
    rows=read(OUT/f'model_{i+1}_evaluation_metrics.csv')
    a=np.array([float(r['sensitivity'])*100 for r in rows]);b=np.array([float(r['specificity'])*100 for r in rows])
    y=np.arange(8)
    ax.axhspan(6.55,7.45,color='#EFF3F7')
    ax.hlines(y,np.minimum(a,b),np.maximum(a,b),color='#C7D2DD',lw=2)
    ax.scatter(a,y,s=36,color=BLUE,zorder=3);ax.scatter(b,y,s=36,color=GREEN,marker='s',zorder=3)
    ax.set_title(titles[i]+'\n'+datasets[i],fontsize=11,pad=13)
    ax.set_xlim(0,105);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Значение, %')
    ax.grid(axis='x',color='#E6EBF0');ax.set_axisbelow(True)
    ax.set_yticks(y,CODES+['Среднее']);ax.set_ylim(7.6,-.6)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=BLUE,label='Чувствительность'),Line2D([],[],marker='s',ls='',color=GREEN,label='Специфичность')],loc='upper center',bbox_to_anchor=(.52,.99),ncol=2,frameon=False)
fig.text(.09,.035,'Среднее — равный вес семи классов. Модели 1 и 2: argmax; модель 3: фиксированные пороги.',fontsize=9,color='#56677A')
save(fig,'figure_3_1_sensitivity_specificity')

paths=[ROOT/'reports/test_evaluation/test_predictions.csv',ROOT/'models/model_2_finetuned/improved_external_predictions.csv',ROOT/'models/model_3_calibrated/final_test_probabilities.csv']
colors=['#AA783B','#428A5B','#8961A6','#6498A5','#CD4C51','#5775B4','#A17D9C']
fig,axs=plt.subplots(1,3,figsize=(11.8,4.5),sharex=True,sharey=True)
fig.subplots_adjust(left=.075,right=.985,top=.75,bottom=.20,wspace=.15)
for i,(ax,path) in enumerate(zip(axs,paths)):
    rows=read(path);curves=[];aucs=[]
    for code,color in zip(CODES,colors):
        y=np.array([r['dx']==code for r in rows]);s=np.array([float(r['score_'+code]) for r in rows])
        fpr,tpr,_=roc_curve(y,s,drop_intermediate=False);curves.append((fpr,tpr));aucs.append(roc_auc_score(y,s))
        ax.plot(fpr,tpr,color=color,lw=1.1,alpha=.8)
    grid=np.unique(np.concatenate([x for x,y in curves]));avg=np.mean([np.interp(grid,x,y) for x,y in curves],axis=0)
    ax.plot(grid,avg,color=INK,lw=2.2)
    ax.plot([0,1],[0,1],ls='--',color='#B8C2CD',lw=.8)
    ax.text(.97,.06,('Macro-AUC = %.4f'%np.mean(aucs)).replace('.',','),transform=ax.transAxes,ha='right',fontsize=10,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    ax.set_title(titles[i]+'\n'+datasets[i],fontsize=11,pad=12)
    ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.grid(color='#E6EBF0');ax.set_xlabel('1 − специфичность')
axs[0].set_ylabel('Чувствительность')
handles=[Line2D([],[],color=c,label=code,lw=2) for code,c in zip(CODES,colors)]+[Line2D([],[],color=INK,lw=2.5,label='Средняя ROC')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.99),ncol=8,frameon=False,columnspacing=1.25,handlelength=1.7)
fig.text(.075,.04,'ROC построены по схеме «один класс против остальных»; тестовые выборки различаются.',fontsize=9,color='#56677A')
save(fig,'figure_3_2_roc')

paths=[ROOT/'models/model_3_calibrated/baseline_argmax_final_metrics_by_class.csv',ROOT/'models/model_3_calibrated/improved_argmax_final_metrics_by_class.csv',ROOT/'models/model_3_calibrated/fixed_thresholds_final_test.csv']
fig,axs=plt.subplots(1,3,figsize=(11.8,3.3),sharey=True)
fig.subplots_adjust(left=.065,right=.985,top=.76,bottom=.26,wspace=.18)
values=[]
for path in paths:
    r=next(r for r in read(path) if r['class']=='mel')
    values.append([float(r.get('sensitivity',r.get('recall')))*100,float(r['specificity'])*100,float(r['precision'])*100])
values=np.array(values)
for j,(ax,label) in enumerate(zip(axs,['Чувствительность','Специфичность','Точность положительных\nпредсказаний'])):
    bars=ax.bar([0,1,2],values[:,j],color=['#9BAABB',BLUE,GREEN],width=.57,zorder=3)
    ax.bar_label(bars,labels=[f'{v:.1f}'.replace('.',',') for v in values[:,j]],padding=4,fontsize=10)
    ax.set_title(label,fontsize=11,pad=12);ax.set_xticks([0,1,2],['Исходная','Дообучение','+ пороги'],fontsize=9)
    ax.set_ylim(0,105);ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',color='#E6EBF0')
axs[0].set_ylabel('Значение, %')
fig.text(.065,.055,'Класс mel · одна итоговая выборка ISIC 2019 · 1490 изображений, из них 323 — меланома.',fontsize=9,color='#56677A')
save(fig,'figure_3_3_melanoma_tradeoff')
print('Saved three compact chapter figures in PNG, SVG and PDF.')
