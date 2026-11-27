"""Precision–recall diagnostics from saved N236 held-out predictions; no refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,precision_recall_curve
from core import ROOT

RES=ROOT/'04_Results';run=RES/'Classification_N236_Final'
metrics=pd.read_csv(RES/'classification_nested_24.csv')
for i,r in metrics.iterrows():
    ratio=round(100*(1-r.test_size));test=round(100*r.test_size)
    folder=run/'CLF'/r.target/f'train{ratio}_test{test}'/r.model
    held=pd.read_csv(folder/'test_predictions.csv');oof=pd.read_csv(folder/'nested_oof_predictions.csv')
    metrics.loc[i,'Test_AP']=average_precision_score(held.actual,held.decision_score)
    metrics.loc[i,'CV_OOF_AP']=np.mean([average_precision_score(g.actual,g.decision_score) for _,g in oof.groupby('repeat')])
    metrics.loc[i,'Test_positive_prevalence']=held.actual.mean()
metrics.to_csv(RES/'classification_nested_24.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(9,3.9),layout='constrained')
for ax,(target,title) in zip(axes,[('bead_flag','Bead presence'),('thick_flag','Diameter ≥ 1,000 nm')]):
    for name,color in [('GB','#276B8E'),('SVC','#D68942')]:
        held=pd.read_csv(run/'CLF'/target/'train80_test20'/name/'test_predictions.csv')
        precision,recall,_=precision_recall_curve(held.actual,held.decision_score)
        ap=average_precision_score(held.actual,held.decision_score)
        ax.step(recall,precision,where='post',color=color,label=f'{name} · AP = {ap:.3f}',linewidth=1.7)
    ax.axhline(held.actual.mean(),color='#6c7980',linestyle='--',linewidth=1,label=f'Positive prevalence = {held.actual.mean():.3f}')
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1.02),ylim=(0,1.04),title=f'{title}\nTest n = {len(held)}; positive n = {int(held.actual.sum())}')
    ax.legend(frameon=False,fontsize=8,loc='lower left');ax.grid(alpha=.15)
name='Figure_S3_precision_recall';fig.savefig(ROOT/'02_Figures'/(name+'.pdf'),bbox_inches='tight');fig.savefig(ROOT/'02_Figures'/(name+'.png'),dpi=600,bbox_inches='tight');fig.savefig(ROOT/'_qa'/(name+'_preview.png'),dpi=110,bbox_inches='tight');plt.close(fig)
p=RES/'figure_captions.json';captions=json.loads(p.read_text(encoding='utf-8'))
captions[name]='Precision–recall curves for GB and SVC on the 80/20 test partitions from the same N236 source dataset. AP denotes average precision, not trapezoidal interpolation of the curve. Dashed lines show test positive prevalence. The small positive counts limit the precision of these conditional estimates; the curves do not establish prospective performance or probability calibration.'
p.write_text(json.dumps(captions,ensure_ascii=False,indent=2),encoding='utf-8')
print('Precision–recall diagnostics generated from archived predictions without refitting.')
