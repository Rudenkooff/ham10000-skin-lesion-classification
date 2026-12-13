from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'models/model_3_calibrated/class_thresholds_calibration.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'font.weight':'bold','axes.titleweight':'bold','axes.labelweight':'bold','svg.fonttype':'none'})
fig,(a,b)=plt.subplots(1,2,figsize=(17,8),gridspec_kw={'width_ratios':[.85,1.4]})
fig.subplots_adjust(left=.065,right=.97,top=.80,bottom=.28,wspace=.27)
fig.suptitle('Подбор порогов на калибровочной выборке',fontsize=24,y=.96)
fig.text(.5,.89,'Для каждого класса выбран максимальный порог при чувствительности не ниже 85 %',ha='center',fontsize=14)
y=np.arange(len(df))
a.barh(y,df.threshold,color='#326FA1',height=.58)
for i,t in enumerate(df.threshold): a.text(t+.005,i,f'{t:.4f}'.replace('.',','),va='center',fontsize=15)
a.set_yticks(y,df['class']);a.invert_yaxis();a.set_xlim(0,.32);a.set_xlabel('Порог оценки класса');a.set_title('Сохранённые пороги',pad=17,fontsize=18)
a.set_xticks([0,.1,.2,.3],['0','0,1','0,2','0,3'])
w=.32
b.barh(y-w/2,df.sensitivity*100,height=w,color='#DF862F',label='Чувствительность')
b.barh(y+w/2,df.specificity*100,height=w,color='#29977D',label='Специфичность')
for i,row in df.iterrows():
 for v,dy in [(row.sensitivity*100,-w/2),(row.specificity*100,w/2)]:
  b.text(v-1.0,i+dy,f'{v:.1f}'.replace('.',','),ha='right',va='center',color='white',fontsize=13)
b.axvline(85,color='#202020',ls='--',lw=1.6,label='Целевая чувствительность: 85 %')
b.set_xlim(0,102);b.set_yticks(y,[f'{r["class"]}  (n = {int(r.support)})' for _,r in df.iterrows()],fontsize=12);b.invert_yaxis()
b.set_xlabel('Значение показателя, %');b.set_title('Показатели при выбранных порогах',pad=17,fontsize=18)
fig.legend(*b.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.105),fontsize=11,frameon=False,ncol=3)
for ax in (a,b):
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)
fig.text(.5,.065,'n — число изображений истинного класса. Для vasc: ceil(0,85 × 13) = 12; 12/13 = 92,3 %.\nПоказатели получены при настройке порогов и не являются результатами итогового тестирования.',ha='center',fontsize=12,linespacing=1.6)
for ext in ('png','svg'):
 path=root/'reports/figures'/f'threshold_calibration_explained.{ext}'
 fig.savefig(path,dpi=320,bbox_inches='tight',facecolor='white')
 print(path)


