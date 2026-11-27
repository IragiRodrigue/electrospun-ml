"""Fast numerical and deployment checks; full refitting uses reproduce_study.py."""
import json
import numpy as np
import pandas as pd
from core import ROOT,FEATURES,MODELS
from application_model import ApplicationModels,descriptors

if __name__=='__main__':
    assert len(FEATURES)==24 and len(set(FEATURES))==24
    assert len(MODELS)==7 and not {'SVR','KRR','DT'}&set(MODELS)
    definitions=json.loads((ROOT/'03_Code/variable_dictionary.json').read_text(encoding='utf-8'))
    assert [row[0] for row in definitions]==FEATURES
    assert len(set(row[1] for row in definitions))==24
    metrics=pd.read_csv(ROOT/'04_Results/regression_fixed_24.csv')
    assert len(metrics)==21 and not metrics.duplicated(['dataset','split','model']).any()
    assert set(metrics.model)==set(MODELS)
    reference=pd.read_csv(ROOT/'04_Results/fixed_parameter_reference.csv')
    merged=metrics.merge(reference,on=['dataset','split','model'],suffixes=('','_ref'),validate='one_to_one')
    for col in ['CV_R2','CV_MAE','Test_R2','Test_MAE','Test_RMSE']:
        assert np.allclose(merged[col],merged[col+'_ref'],rtol=0,atol=1e-7)
    runtime=ApplicationModels();config=runtime.config()
    assert len(config['examples'])>0
    recipe=config['examples'][0]['recipe']
    for model in MODELS:
        result=runtime.forward(recipe,model)
        assert len(result['descriptors'])==24 and np.isfinite(result['prediction_nm'])
    result=runtime.forward(recipe,'ETR','SVC')
    assert result['classifications']['bead_flag']['score_kind']=='decision_margin'
    for target in [200,500,1000]:
        result=runtime.inverse(target,.2)
        assert len(result['candidates'])==5
        assert all(row['bead_probability']<=.2 for row in result['candidates'])
    bad=dict(recipe,collector_distance_cm=0)
    try:descriptors(bad)
    except ValueError:pass
    else:raise AssertionError('Zero collector distance was not rejected')
    print('Verified: seven models, 24 abbreviated inputs, 21 metrics, both classifier modes and bounded candidates.')
