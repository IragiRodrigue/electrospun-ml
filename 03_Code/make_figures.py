"""Publication figures from the verified revision, PDF vectors and 600 dpi PNG."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(v,'1')
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error
from core import ROOT,FEATURES,MODELS
from application_model import ApplicationModels

FIG=ROOT/'02_Figures';RES=ROOT/'04_Results'
FIG.mkdir(exist_ok=True)
(ROOT/'_qa').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                     'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
COLORS=['#276B8E','#D68942','#528A6D']
dictionary=json.loads((Path(__file__).parent/'variable_dictionary.json').read_text(encoding='utf-8'))
ABBR={r[0]:r[1] for r in dictionary}
metrics=pd.read_csv(RES/'regression_fixed_24.csv')
pred=pd.read_csv(RES/'regression_predictions_24.csv')
clf=pd.read_csv(RES/'classification_nested_24.csv')
captions={}

def save(fig,name,caption):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=600,bbox_inches='tight')
    # Compact QA image is not a submission figure.
    fig.savefig(ROOT/'_qa'/(name+'_preview.png'),dpi=110,bbox_inches='tight')
    plt.close(fig);captions[name]=caption

fig,ax=plt.subplots(figsize=(11,6.2));ax.set_xlim(0,11);ax.set_ylim(0,6.2);ax.axis('off')
def box(x,y,w,h,text,color='#edf4f6'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.12',facecolor=color,edgecolor='#95aeb9',linewidth=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color='#516e7b',linewidth=1))
box(.2,4.9,3.1,.9,'343 archived laboratory records\nPCL, gelatin and blends')
box(4,4.9,3.1,.9,'Nominal physicochemical descriptors\n24 retained inputs')
box(7.8,4.9,2.9,.9,'Full-cohort ETR sensitivity\nNo response-based row removal','#f7efe4')
arrow((3.45,5.35),(3.85,5.35));arrow((7.25,5.35),(7.65,5.35))
box(.2,2.8,3.1,1.3,'Historical response-informed subsets\n192 records + 44 or 60 additions\nN236 and N252 overlap')
box(4,2.8,3.1,1.3,'Seven fixed-parameter ensembles\nETR, HGB, RF, GB, GB Huber, ADA, XGB\nThree splits; five-fold training CV')
box(7.8,2.8,2.9,1.3,'Morphology classification\nN256 bead labels\nN258 diameter-regime labels\nGB and SVC; nested optimization')
arrow((1.75,4.75),(1.75,4.25));arrow((3.45,3.45),(3.85,3.45));arrow((5.55,4.75),(5.55,4.25));arrow((7.15,4.8),(8.0,4.25))
box(2.1,.6,6.9,1.1,'Auditable web application\nRecipe descriptors → diameter and morphology assessment\nBounded candidate conditions requiring experimental validation','#eaf2ec')
arrow((5.55,2.65),(5.55,1.9));arrow((9.25,2.65),(8.5,1.9))
save(fig,'Figure_1_workflow','Study workflow. Historical response-informed subsets are distinguished from the full-cohort sensitivity analysis. The N236/N252 regression subsets are overlapping, not independent validation cohorts. All model outputs remain exploratory.')

datasets={label:pd.read_excel(ROOT/'06_Data'/name) for label,name in [('FULL343','dataset_full_343_physicochemical.xlsx'),('N236','dataset_236_plus44.xlsx'),('N252','dataset_252_plus60.xlsx')]}
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for (label,d),color in zip(datasets.items(),COLORS):
    axes[0].hist(d.diameter_nm,bins=np.arange(0,3801,200),histtype='step',linewidth=1.8,density=True,label=label,color=color)
axes[0].set(xlabel='Observed diameter (nm)',ylabel='Probability density');axes[0].legend(frameon=False)
axes[1].boxplot([d.diameter_nm for d in datasets.values()],tick_labels=list(datasets),showfliers=True,widths=.5)
axes[1].set(ylabel='Observed diameter (nm)');axes[1].grid(axis='y',alpha=.15)
save(fig,'Figure_2_distributions','Observed diameter distributions of the full 343-record cohort and the overlapping N236/N252 subsets. Histogram densities use common bin edges. Boxplots show quartiles, medians, whiskers and individual tail observations; tail observations are not automatically measurement errors.')

fig,axes=plt.subplots(2,2,figsize=(10,7.4),layout='constrained')
for i,ds in enumerate(['N236','N252']):
    for j,(key,title) in enumerate([('CV_R2','Training-only OOF R²'),('Test_R2','Test R²')]):
        arr=metrics[metrics.dataset==ds].pivot(index='model',columns='split',values=key).loc[MODELS,['80/20','70/30','75/25']].to_numpy()
        ax=axes[i,j];im=ax.pcolormesh(np.arange(4),np.arange(8),arr,cmap='YlGnBu',vmin=.35,vmax=.95,edgecolors='white',linewidth=.8)
        ax.set_xticks(np.arange(3)+.5,['80/20','70/30','75/25']);ax.set_yticks(np.arange(7)+.5,[m.replace('_',' ') for m in MODELS]);ax.invert_yaxis();ax.set_title(f'{ds} · {title}')
        for y in range(7):
            for x in range(3):ax.text(x+.5,y+.5,f'{arr[y,x]:.3f}',ha='center',va='center',color='white' if arr[y,x]>.76 else '#102b3b',fontsize=9)
        fig.colorbar(im,ax=ax,fraction=.04,pad=.03,label='R²')
save(fig,'Figure_3_benchmark','Seven-model fixed-parameter benchmark using the same 24 inputs. Left panels are pooled five-fold out-of-fold scores on TRAIN; right panels are test scores. These results do not validate the preceding dataset or feature-selection decisions.')

fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
full=pd.read_csv(RES/'full343_predictions_test20.csv')
for i,(label,data) in enumerate([('N236',pred[(pred.dataset=='N236')&(pred.model=='ETR')&(pred['split']=='80/20')]),('FULL343',full)]):
    for j,role in enumerate(['CV','Test']):
        d=data[data.role==role];ax=axes[i,j]
        ax.scatter(d.actual_nm,d.prediction_nm,s=24,alpha=.7,color=COLORS[j],edgecolors='white',linewidth=.4)
        ax.plot([0,3800],[0,3800],'--',color='#677985',linewidth=1)
        ax.set(xlim=(0,3800),ylim=(0,3800),xlabel='Observed diameter (nm)',ylabel='Predicted diameter (nm)',title=f'{label} · {"OOF" if role=="CV" else "Test"} · n={len(d)}')
        ax.text(.04,.95,f'R² = {r2_score(d.actual_nm,d.prediction_nm):.3f}\nMAE = {mean_absolute_error(d.actual_nm,d.prediction_nm):.1f} nm',transform=ax.transAxes,va='top',fontsize=9)
save(fig,'Figure_4_selection_audit','ETR parity plots for N236 and the full 343-record cohort, using identical fixed model settings and the 80/20 protocol. The dashed line is identity. Cross-validation and test observations are shown separately. The cohorts have different composition and target distributions; the difference is descriptive, not a causal estimate of cleaning effectiveness.')

runtime=ApplicationModels();data=datasets['N236'];test_ids=pred[(pred.dataset=='N236')&(pred.model=='ETR')&(pred['split']=='80/20')&(pred.role=='Test')].row_id.to_numpy(dtype=int)
def original_scale_r2(model,X,y):return r2_score(y,np.clip(model.predict(X),0,None))
importance=permutation_importance(runtime.models['ETR'],data.iloc[test_ids][FEATURES],data.iloc[test_ids].diameter_nm,scoring=original_scale_r2,n_repeats=5,random_state=42,n_jobs=1)
imp=pd.DataFrame(dict(feature=FEATURES,abbreviation=[ABBR[f] for f in FEATURES],importance=importance.importances_mean,std=importance.importances_std)).sort_values('importance',ascending=False)
imp.to_csv(RES/'ETR24_permutation_importance.csv',index=False)
fig,ax=plt.subplots(figsize=(7.5,5),layout='constrained');d=imp.head(12).sort_values('importance')
ax.barh(d.abbreviation,d.importance,xerr=d['std'],capsize=2,color=COLORS[0]);ax.axvline(0,color='#6c7980',linewidth=.7);ax.set(xlabel='Decrease in test R² after permutation',ylabel='Input abbreviation');ax.grid(axis='x',alpha=.15)
save(fig,'Figure_5_importance','Top 12 ETR permutation importances for the N236 80/20 test partition. Bars are mean R² decreases across five permutations; error bars are their standard deviations, not confidence intervals. Abbreviations are defined in Table S1. Correlated and derived descriptors share information; importances do not establish causal mechanisms or effect directions.')

fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for row,(target,label) in enumerate([('bead_flag','Bead presence'),('thick_flag','Diameter ≥ 1,000 nm')]):
    for col,(cv,test,metric) in enumerate([('CV_OOF_F1','Test_F1','F1'),('CV_OOF_ROC_AUC','Test_ROC_AUC','ROC-AUC')]):
        ax=axes[row,col];positions=np.arange(3);width=.19
        for k,(model,color) in enumerate([('GB',COLORS[0]),('SVC',COLORS[1])]):
            d=clf[(clf.target==target)&(clf.model==model)].set_index('test_size').loc[[.2,.3,.25]]
            ax.bar(positions+(k*2-1.5)*width,d[cv],width,label=f'{model} nested OOF',color=color,alpha=.48)
            ax.bar(positions+(k*2-.5)*width,d[test],width,label=f'{model} test',color=color)
        ax.set_xticks(positions,['80/20','70/30','75/25']);ax.set(ylim=(0,1.05),ylabel=metric,title=label);ax.grid(axis='y',alpha=.15)
        if row==0 and col==0:ax.legend(fontsize=8,frameon=False,ncol=2)
save(fig,'Figure_6_classification','GB and SVC classification using the common 24-input space. F1 and ROC-AUC are shown for nested out-of-fold evaluation and the test partitions. Bead classification excludes two unknown labels (N256); the diameter-regime task uses N258. The classifier protocol differs from the fixed-parameter regression benchmark.')

candidate_rows=[]
for target in [200,500,1000]:
    result=runtime.inverse(target,.2)
    for rank,row in enumerate(result['candidates'],1):
        candidate_rows.append(dict(target_nm=target,rank=rank,prediction_nm=row['prediction_nm'],target_deviation_nm=row['target_deviation_nm'],bead_probability=row['bead_probability'],source_row=row['source_row'],variant=row['variant'],**row['recipe']))
candidate=pd.DataFrame(candidate_rows);candidate.to_csv(RES/'inverse_candidate_conditions.csv',index=False)
best=candidate[candidate['rank']==1]
fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained');x=np.arange(len(best))
ax.bar(x-.18,best.target_nm,.36,label='Requested target',color='#b9cbd3');ax.bar(x+.18,best.prediction_nm,.36,label='ETR prediction',color=COLORS[0]);ax.set_xticks(x,[f'{t:g} nm' for t in best.target_nm]);ax.set(ylabel='Diameter (nm)',xlabel='Candidate-generation target');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15)
for xx,(_,r) in zip(x,best.iterrows()):ax.text(xx,r.prediction_nm+35,f'GB P(bead)={r.bead_probability:.3f}',ha='center',fontsize=8)
save(fig,'Figure_8_candidates','Illustrative bounded candidate conditions generated by ETR and screened with GB bead probability ≤0.20. Agreement with the requested target measures surrogate self-consistency, not accuracy on fabricated fibers. All candidates require prospective experimental testing.')

fig,ax=plt.subplots(figsize=(10,9),layout='constrained')
corr=data[FEATURES].corr().to_numpy();im=ax.pcolormesh(corr,cmap='RdBu_r',vmin=-1,vmax=1,edgecolors='white',linewidth=.2)
ax.set_xticks(np.arange(24)+.5,[ABBR[f] for f in FEATURES],rotation=90,fontsize=8);ax.set_yticks(np.arange(24)+.5,[ABBR[f] for f in FEATURES],fontsize=8);ax.invert_yaxis();fig.colorbar(im,ax=ax,label='Pearson r',fraction=.04)
save(fig,'Figure_S2_correlations','Pearson correlations of the 24 retained inputs in N236. This descriptive matrix documents redundancy and was not used as an independent validation of feature selection.')

error_rows=[]
for ds in ['N236','N252']:
    d=pred[(pred.dataset==ds)&(pred.model=='ETR')&(pred['split']=='80/20')&(pred.role=='Test')].copy()
    total=((d.actual_nm-d.prediction_nm)**2).sum()
    for label,mask in [('<500 nm',d.actual_nm<500),('500–<1000 nm',(d.actual_nm>=500)&(d.actual_nm<1000)),('≥1000 nm',d.actual_nm>=1000)]:
        sub=d[mask]
        error_rows.append(dict(dataset=ds,regime=label,N=len(sub),MAE=mean_absolute_error(sub.actual_nm,sub.prediction_nm),RMSE=root_mean_squared_error(sub.actual_nm,sub.prediction_nm),R2=r2_score(sub.actual_nm,sub.prediction_nm) if len(sub)>1 else np.nan,SSE_fraction=((sub.actual_nm-sub.prediction_nm)**2).sum()/total))
pd.DataFrame(error_rows).to_csv(RES/'ETR_error_subgroups.csv',index=False)

original=ROOT.parent/'02_Figures/Figure_5.png'
if original.exists():shutil.copy2(original,FIG/'Figure_S1_laboratory_morphologies.png')
else:assert (FIG/'Figure_S1_laboratory_morphologies.png').exists(),'Original laboratory panel must be supplied separately'
captions['Figure_7_application']='ElectroSpinML application. The interface accepts recipe-level composition and process conditions, calculates the retained 24 descriptors, and reports diameter and morphology assessments with their evaluation scope. Candidate generation and model comparison are separate modules. The displayed interface is a functioning local application, not an independent experimental validation.'
captions['Figure_S1_laboratory_morphologies']='Original laboratory collection photographs and SEM illustrations retained from the source package. Panels (a,b) show collected mats; (c) shows a failed gelatin morphology; (d–f) show continuous gelatin, PCL/gelatin and PCL fibers. Original calibrated 20 µm bars in (c–f) are preserved. These images illustrate laboratory morphologies and are not prospective validation of the generated candidate conditions.'
(RES/'figure_captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2),encoding='utf-8')
print('Scientific figures and supporting tables generated.',flush=True)
