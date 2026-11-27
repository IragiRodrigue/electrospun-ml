"""Full-cohort sensitivity: same ETR parameters, without response-informed row removal."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(v,'1')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold
from joblib import Parallel,delayed
from core import ROOT,FEATURES,pipeline,scores

def evaluate(size):
    df=pd.read_excel(ROOT/'06_Data/dataset_full_343_physicochemical.xlsx');X=df[FEATURES];y=df.diameter_nm.to_numpy()
    bins=pd.qcut(y,5,labels=False,duplicates='drop')
    tr,te=train_test_split(np.arange(len(y)),test_size=size,stratify=bins,random_state=42)
    m=pipeline('ETR');oof=np.zeros(len(tr))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(X.iloc[tr],np.asarray(bins)[tr]):
        m.fit(X.iloc[tr[a]],y[tr[a]]);oof[b]=np.clip(m.predict(X.iloc[tr[b]]),0,None)
    m.fit(X.iloc[tr],y[tr]);pred=np.clip(m.predict(X.iloc[te]),0,None)
    rows=[]
    for role,indices,values in [('CV',tr,oof),('Test',te,pred)]:
        rows.extend(dict(dataset='FULL343',split=f'{round((1-size)*100)}/{round(size*100)}',model='ETR',role=role,row_id=int(i),actual_nm=float(y[i]),prediction_nm=float(p)) for i,p in zip(indices,values))
    pd.DataFrame(rows).to_csv(ROOT/'04_Results'/f'full343_predictions_test{round(size*100)}.csv',index=False)
    return dict(dataset='FULL343',model='ETR',split=f'{round((1-size)*100)}/{round(size*100)}',N_train=len(tr),N_test=len(te),**{'CV_'+k:v for k,v in scores(y[tr],oof).items()},**{'Test_'+k:v for k,v in scores(y[te],pred).items()})

if __name__=='__main__':
    results=Parallel(n_jobs=3)(delayed(evaluate)(size) for size in [.2,.3,.25])
    pd.DataFrame(results).to_csv(ROOT/'04_Results/full_cohort_ETR_sensitivity.csv',index=False)
    print(pd.DataFrame(results).round(4).to_string(index=False),flush=True)
