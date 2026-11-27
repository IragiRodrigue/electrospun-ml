"""Tree SHAP and dataset summaries for the author's retained manuscript structure."""
from pathlib import Path
import json,sys,os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(v,'1')
ROOT=Path(__file__).resolve().parents[1]
local=ROOT/'_qa/shap_runtime'
if local.exists():sys.path.insert(0,str(local))
import shap
import numpy as np
import pandas as pd
import joblib
from core import FEATURES

if __name__=='__main__':
    res=ROOT/'04_Results';data=pd.read_excel(ROOT/'06_Data/dataset_236_plus44.xlsx')
    predictions=pd.read_csv(res/'regression_predictions_24.csv')
    selected=predictions.query("dataset=='N236' and model=='ETR' and split=='80/20' and role=='Test'")
    X=data.iloc[selected.row_id.astype(int)][FEATURES]
    bundle=joblib.load(res/'Deployment_Models/ETR.joblib');pipe=bundle['pipeline']
    Z=pipe.named_steps['scale'].transform(pipe.named_steps['impute'].transform(X))
    estimator=pipe.named_steps['model'].regressor_
    explainer=shap.TreeExplainer(estimator,feature_perturbation='tree_path_dependent',model_output='raw')
    values=explainer.shap_values(Z,check_additivity=True)
    base=float(np.asarray(explainer.expected_value).reshape(-1)[0])
    max_error=float(np.max(abs(base+values.sum(axis=1)-estimator.predict(Z))))
    assert max_error<1e-7,max_error
    pd.DataFrame(values,columns=FEATURES).assign(row_id=selected.row_id.to_numpy()).to_csv(res/'ETR_SHAP_log_diameter_test80.csv',index=False)
    summary=pd.DataFrame({'feature':FEATURES,'mean_abs_SHAP':np.abs(values).mean(axis=0)}).sort_values('mean_abs_SHAP',ascending=False)
    summary.to_csv(res/'ETR_SHAP_importance.csv',index=False)
    report=dict(model='ETR',source_cohort='N236',split='80/20',role='Test',N=len(X),features=24,shap_version=shap.__version__,model_output='log1p(diameter_nm)',feature_perturbation='tree_path_dependent',expected_value=base,max_additivity_error=max_error,interpretation='Associations in the fitted log-diameter model; not causal effects or contributions measured in nm.')
    (res/'ETR_SHAP_protocol.json').write_text(json.dumps(report,indent=2))
    stats={'N':len(data),'diameter_min':float(data.diameter_nm.min()),'diameter_max':float(data.diameter_nm.max()),'diameter_mean':float(data.diameter_nm.mean()),'diameter_sd':float(data.diameter_nm.std(ddof=1)),'diameter_median':float(data.diameter_nm.median()),'below500':int((data.diameter_nm<500).sum()),'atleast1000':int((data.diameter_nm>=1000).sum()),'bead_eligible':int(data.bead_flag.isin([0,1]).sum()),'bead_positive':int((data.bead_flag==1).sum())}
    (res/'N236_descriptive_statistics.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(report,indent=2),flush=True);print(summary.head(10).to_string(index=False),flush=True);print(json.dumps(stats),flush=True)
