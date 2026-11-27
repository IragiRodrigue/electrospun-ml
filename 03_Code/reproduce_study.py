"""Reproduce all 42 retained fixed-parameter results, predictions and deployment models."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel,delayed
from sklearn.model_selection import train_test_split,StratifiedKFold
from core import ROOT,FEATURES,MODELS,pipeline,scores

OUT=ROOT/'04_Results'

def case(n,suffix,size):
    df=pd.read_excel(ROOT/'06_Data'/f'dataset_{n}_{suffix}.xlsx')
    X=df[FEATURES].replace([np.inf,-np.inf],np.nan);y=df.diameter_nm.to_numpy()
    bins=pd.qcut(y,q=5,labels=False,duplicates='drop')
    tr,te=train_test_split(np.arange(len(y)),test_size=size,stratify=bins,random_state=42)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X.iloc[tr],np.asarray(bins)[tr]))
    ratio=f'{round((1-size)*100)}/{round(size*100)}'
    rows=[];predictions=[]
    for name in MODELS:
        model=pipeline(name);oof=np.zeros(len(tr))
        for a,b in folds:
            model.fit(X.iloc[tr[a]],y[tr[a]]);oof[b]=np.clip(model.predict(X.iloc[tr[b]]),0,None)
        model.fit(X.iloc[tr],y[tr])
        pred=np.clip(model.predict(X.iloc[te]),0,None)
        trainpred=np.clip(model.predict(X.iloc[tr]),0,None)
        row=dict(dataset=f'N{n}',split=ratio,model=name,N=n,N_train=len(tr),N_test=len(te),n_features=24)
        for prefix,actual,p in [('CV',y[tr],oof),('Test',y[te],pred),('Train',y[tr],trainpred)]:
            row.update({prefix+'_'+k:v for k,v in scores(actual,p).items()})
        rows.append(row)
        for role,ids,actual,values in [('CV',tr,y[tr],oof),('Test',te,y[te],pred),('Train',tr,y[tr],trainpred)]:
            predictions.extend(dict(dataset=f'N{n}',split=ratio,model=name,role=role,row_id=int(i),actual_nm=float(a),prediction_nm=float(p)) for i,a,p in zip(ids,actual,values))
        if n==236 and size==.2:
            folder=OUT/'Deployment_Models';folder.mkdir(exist_ok=True)
            joblib.dump(dict(pipeline=model,features=FEATURES,model=name,dataset='N236',split='80/20',fit_scope='TRAIN 188 observations'),folder/f'{name}.joblib',compress=3)
        print(f'Reproduced N{n} {ratio} {name}: test R2={row["Test_R2"]:.6f}',flush=True)
    return rows,predictions

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    results=Parallel(n_jobs=3)(delayed(case)(n,suffix,size) for n,suffix in [(236,'plus44'),(252,'plus60')] for size in [.2,.3,.25])
    metrics=pd.DataFrame([row for rows,_ in results for row in rows])
    predictions=pd.DataFrame([row for _,rows in results for row in rows])
    reference=pd.read_csv(OUT/'fixed_parameter_reference.csv')
    check=metrics.merge(reference,on=['dataset','split','model'],suffixes=('','_reference'),validate='one_to_one')
    assert len(check)==42
    for col in ['CV_R2','CV_MAE','Test_R2','Test_MAE','Test_RMSE']:
        assert np.allclose(check[col],check[col+'_reference'],rtol=0,atol=1e-7),(col,float(abs(check[col]-check[col+'_reference']).max()))
    metrics.to_csv(OUT/'regression_fixed_24.csv',index=False)
    predictions.to_csv(OUT/'regression_predictions_24.csv',index=False)
    (OUT/'reproduction_verification.json').write_text(json.dumps(dict(cases=42,max_absolute_difference={col:float(abs(check[col]-check[col+'_reference']).max()) for col in ['CV_R2','CV_MAE','Test_R2','Test_MAE','Test_RMSE']},model_order=MODELS),indent=2))
    print('All 42 fixed-parameter comparisons reproduced and verified.',flush=True)
