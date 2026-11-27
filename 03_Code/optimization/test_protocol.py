"""Tests des invariants du protocole, pas des scores scientifiques attendus."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler
from models import REG_MODELS,CLF_MODELS,build_model
from protocol import load_data,holdout_indices,cv_indices,predict_values,metrics
from optimize import names

FEATURES=json.loads((Path(__file__).parent/'features_24.json').read_text(encoding='utf-8'))


class ProtocolTests(unittest.TestCase):
    def test_unknown_labels_are_excluded_not_negatives(self):
        frame=pd.DataFrame({f:np.arange(4,dtype=float)+1 for f in FEATURES})
        frame['bead_flag']=[0.,1.,9.,np.nan]
        frame['bead_flag_clean']=[0,1,0,0]
        frame['diameter_nm']=[100.,1100.,np.nan,1200.]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.csv';frame.to_csv(path,index=False)
            _,y,ids,_,report=load_data(path,'bead_flag',FEATURES)
            self.assertEqual(y.tolist(),[0,1]);self.assertEqual(ids.tolist(),[0,1])
            self.assertEqual(report['N_excluded'],2)
            _,y,ids,_,_=load_data(path,'thick_flag',FEATURES)
            self.assertEqual(y.tolist(),[0,1,1]);self.assertEqual(ids.tolist(),[0,1,3])

    def test_groups_remain_disjoint_at_all_levels(self):
        X=pd.DataFrame(np.arange(120*24).reshape(120,24),columns=FEATURES)
        y=np.tile([0,1,0,1],30);groups=np.repeat(np.arange(30),4)
        tr,te=holdout_indices(X,y,True,.2,42,groups)
        self.assertFalse(set(groups[tr])&set(groups[te]))
        outer=cv_indices(X.iloc[tr],y[tr],True,3,42,groups[tr])
        for a,b in outer:
            self.assertFalse(set(groups[tr[a]])&set(groups[tr[b]]))
            for c,d in cv_indices(X.iloc[tr[a]],y[tr[a]],True,2,42,groups[tr[a]]):
                train_ids=tr[a[c]];val_ids=tr[a[d]]
                self.assertFalse(set(train_ids)&set(te))
                self.assertFalse(set(val_ids)&set(tr[b]))
                self.assertFalse(set(groups[train_ids])&set(groups[val_ids]))

    def test_imputation_is_fitted_on_training_only(self):
        X=pd.DataFrame(np.repeat(np.array([[1.],[5.],[np.nan]]),24,axis=1),columns=FEATURES)
        pipe,space=build_model('ETR',False,'cpu',42,True)
        pipe.set_params(**{k:v[0] for k,v in space.items()})
        pipe.fit(X,np.array([100.,200.,150.]))
        self.assertTrue(np.all(pipe.named_steps['impute'].statistics_==3))
        pipe.predict(pd.DataFrame(np.full((1,24),1e9),columns=FEATURES))
        self.assertTrue(np.all(pipe.named_steps['impute'].statistics_==3))

    def test_svm_alias_is_not_a_duplicate_model(self):
        with self.assertRaises(ValueError): names('SVR,SVM',REG_MODELS)
        self.assertEqual(names('SVM,SVC',CLF_MODELS,True),['SVC'])

    def test_scores_on_original_nm_scale(self):
        values=metrics(np.array([100.,200.]),np.array([110.,180.]),False)
        self.assertAlmostEqual(values['MAE_nm'],15.)
        self.assertAlmostEqual(values['RMSE_nm'],np.sqrt(250.))

    def test_all_search_spaces_have_valid_parameter_names(self):
        for classification,models in [(False,REG_MODELS),(True,CLF_MODELS)]:
            for name in models:
                with self.subTest(classification=classification,model=name):
                    pipe,space=build_model(name,classification,'cpu',42)
                    sampled=next(iter(ParameterSampler(space,n_iter=1,random_state=42)))
                    pipe.set_params(**sampled)


if __name__=='__main__':
    unittest.main()
