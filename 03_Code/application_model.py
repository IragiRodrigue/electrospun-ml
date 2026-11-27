"""Recipe-level inputs, deterministic descriptors and bounded candidate generation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from core import ROOT,FEATURES,MODELS
from chemistry import build_phys,solvent_props,pol_props

RECIPE_FIELDS=['polymer_total_wv_pct','polymer_1_share','solvent_2_ratio','applied_voltage_kv',
               'collector_distance_cm','flow_rate_ml_h','temperature_c','humidity_rh_pct']

def recipe_of(row):
    result={name:float(row[name]) for name in RECIPE_FIELDS}
    for name in ['polymer_1_name','polymer_2_name_clean','solvent_1_name','solvent_2_name']:
        value=row[name]
        result['polymer_2_name' if name=='polymer_2_name_clean' else name]='None' if pd.isna(value) else str(value)
    return result

def prepare_recipe(recipe):
    r=dict(recipe)
    for name in RECIPE_FIELDS:
        r[name]=float(r[name])
        if not np.isfinite(r[name]):raise ValueError(f'Finite value required: {name}')
    for name in ['polymer_total_wv_pct','applied_voltage_kv','collector_distance_cm','flow_rate_ml_h']:
        if r[name]<=0:raise ValueError(f'Positive value required: {name}')
    if not 0<=r['polymer_1_share']<=1 or not 0<=r['solvent_2_ratio']<=1:raise ValueError('Composition fractions must be between 0 and 1')
    if not 0<=r['humidity_rh_pct']<=100:raise ValueError('Humidity must be between 0 and 100%')
    if not -20<=r['temperature_c']<=100:raise ValueError('Temperature is outside the supported input bounds')
    if r['polymer_1_name'] not in pol_props or r['polymer_1_name']=='None':raise ValueError('Unsupported primary polymer')
    if r['polymer_2_name'] not in pol_props:raise ValueError('Unsupported secondary polymer')
    if r['solvent_1_name'] not in solvent_props:raise ValueError('Unsupported primary solvent')
    if r['solvent_2_name']!='None' and r['solvent_2_name'] not in solvent_props:raise ValueError('Unsupported secondary solvent')
    if r['polymer_2_name']=='None' and not np.isclose(r['polymer_1_share'],1):raise ValueError('Single-polymer recipes require a primary-polymer mass fraction of 1')
    if r['solvent_2_name']=='None' and not np.isclose(r['solvent_2_ratio'],0):raise ValueError('Single-solvent recipes require a secondary-solvent volume fraction of 0')
    # A 10 mL reference preparation is sufficient: retained inputs are intensive descriptors.
    volume=10.;mass=r['polymer_total_wv_pct']*volume/100
    r.update(polymer_total_mass_g=mass,polymer_1_mass_g=mass*r['polymer_1_share'],
             polymer_2_mass_g=mass*(1-r['polymer_1_share']),solvent_total_volume_ml=volume,
             solvent_1_volume_ml=volume*(1-r['solvent_2_ratio']),solvent_2_volume_ml=volume*r['solvent_2_ratio'],
             polymer_1_wv_pct=r['polymer_total_wv_pct']*r['polymer_1_share'],
             polymer_2_wv_pct=r['polymer_total_wv_pct']*(1-r['polymer_1_share']),bead_flag=np.nan,diameter_nm=np.nan)
    return r

def descriptors(recipe):
    result=build_phys(pd.DataFrame([prepare_recipe(recipe)]))[FEATURES].iloc[0]
    if not np.isfinite(result.to_numpy(dtype=float)).all():raise ValueError('Recipe produced non-finite descriptors')
    return {key:float(result[key]) for key in FEATURES}

class ApplicationModels:
    def __init__(self):
        self.data=pd.read_excel(ROOT/'06_Data/dataset_236_plus44.xlsx')
        self.metrics=pd.read_csv(ROOT/'04_Results/regression_fixed_24.csv')
        self.class_metrics=pd.read_csv(ROOT/'04_Results/classification_nested_24.csv').dropna(axis=1,how='all')
        self.models={name:joblib.load(ROOT/'04_Results/Deployment_Models'/f'{name}.joblib')['pipeline'] for name in MODELS}
        self.classifiers={}
        for target in ['bead_flag','thick_flag']:
            folder=ROOT/'04_Results/Classification_Models'/target
            for name in ['GB','SVC']:
                file=folder/(f'{name}.joblib' if name=='SVC' else 'best_model.joblib')
                if file.exists():self.classifiers[(target,name)]=joblib.load(file)['pipeline']
        predictions=pd.read_csv(ROOT/'04_Results/regression_predictions_24.csv')
        self.train_ids=predictions[(predictions.dataset=='N236')&(predictions['split']=='80/20')&(predictions.model=='ETR')&(predictions.role=='Train')].row_id.to_numpy(dtype=int)
        self.train=self.data.iloc[self.train_ids][FEATURES]
        self.scaler=StandardScaler().fit(self.train)
        self.z=self.scaler.transform(self.train)
        distances=np.sqrt(((self.z[:,None,:]-self.z[None,:,:])**2).mean(axis=2));np.fill_diagonal(distances,np.inf)
        self.distance_threshold=float(np.quantile(distances.min(axis=1),.95))
        self._candidates=None

    def config(self):
        examples=[]
        # Representative observed recipes, with all descriptors recalculated from the same table.
        for family,group in self.data.groupby(['polymer_1_name','polymer_2_name_clean','solvent_1_name','solvent_2_name'],dropna=False):
            row=group.iloc[len(group)//2]
            try:r=recipe_of(row);descriptors(r)
            except (ValueError,KeyError):continue
            examples.append(dict(label=' / '.join(str(x) for x in family),recipe=r))
        variables=json.loads((Path(__file__).parent/'variable_dictionary.json').read_text(encoding='utf-8'))
        return dict(models=MODELS,features=FEATURES,variables=variables,polymers=list(pol_props),solvents=['None']+list(solvent_props),
                    examples=examples,fit_scope='Fixed-parameter regression, N236, TRAIN 188 / TEST 48; 24 inputs',
                    classification_scope='Nested-optimized GB/SVC; N236 source cohort: 231 eligible bead labels and 236 diameter-regime labels',
                    limitations='Response-informed dataset selection and prior test inspection; prospective experimental validation is required.')

    def classify(self,X,target,name='GB'):
        model=self.classifiers[(target,name)]
        labels=model.predict(X)
        if hasattr(model,'predict_proba'):
            score=model.predict_proba(X)[:,list(model.classes_).index(1)];kind='probability_positive'
        else:score=model.decision_function(X);kind='decision_margin'
        return labels,score,kind

    def forward(self,recipe,name='ETR',classifier='GB'):
        if name not in self.models:raise ValueError('Unknown regression model')
        if classifier not in ['GB','SVC']:raise ValueError('Unknown classifier')
        values=descriptors(recipe);X=pd.DataFrame([values],columns=FEATURES)
        prediction=float(np.clip(self.models[name].predict(X)[0],0,None))
        distance=float(np.sqrt(((self.z-self.scaler.transform(X)[0])**2).mean(axis=1)).min())
        metrics=self.metrics[(self.metrics.dataset=='N236')&(self.metrics['split']=='80/20')&(self.metrics.model==name)].iloc[0]
        clfs={}
        for target in ['bead_flag','thick_flag']:
            label,score,kind=self.classify(X,target,classifier)
            clfs[target]=dict(label=int(label[0]),score=float(score[0]),score_kind=kind,model=classifier)
        return dict(model=name,prediction_nm=prediction,descriptors=values,
                    test_R2=float(metrics.Test_R2),CV_R2=float(metrics.CV_R2),
                    test_MAE_nm=float(metrics.Test_MAE),test_RMSE_nm=float(metrics.Test_RMSE),
                    nearest_training_distance=distance,distance_reference=self.distance_threshold,
                    support='near_training_records' if distance<=self.distance_threshold else 'distant_from_training_records',
                    classifications=clfs)

    def candidates(self):
        if self._candidates is not None:return self._candidates
        rng=np.random.default_rng(42);records=[]
        keys=['polymer_1_name','polymer_2_name_clean','solvent_1_name','solvent_2_name']
        for _,group in self.data.groupby(keys,dropna=False):
            for index,row in group.iterrows():
                try:original=recipe_of(row)
                except (ValueError,KeyError):continue
                for variant in range(5):
                    recipe=dict(original)
                    for field in ['polymer_total_wv_pct','applied_voltage_kv','collector_distance_cm','flow_rate_ml_h']:
                        if variant:
                            recipe[field]=float(np.clip(recipe[field]*rng.uniform(.9,1.1),group[field].min(),group[field].max()))
                    try:raw=prepare_recipe(recipe)
                    except (ValueError,KeyError):continue
                    records.append(dict(source_row=int(index),variant=variant,recipe=recipe,raw=raw))
        X=build_phys(pd.DataFrame([row.pop('raw') for row in records]))[FEATURES]
        if not np.isfinite(X.to_numpy(dtype=float)).all():raise ValueError('Candidate descriptors contain non-finite values')
        for row,features in zip(records,X.to_dict(orient='records')):row['features']={k:float(v) for k,v in features.items()}
        predicted=np.clip(self.models['ETR'].predict(X),0,None)
        _,beads,_=self.classify(X,'bead_flag','GB')
        for row,p,b in zip(records,predicted,beads):row.update(prediction_nm=float(p),bead_probability=float(b))
        self._candidates=records
        return records

    def inverse(self,target,max_bead_probability=.2):
        target=float(target);max_bead_probability=float(max_bead_probability)
        if not np.isfinite(target) or target<=0:raise ValueError('Target diameter must be positive')
        if not 0<=max_bead_probability<=1:raise ValueError('Bead probability threshold must be between 0 and 1')
        rows=[dict(row,target_deviation_nm=abs(row['prediction_nm']-target)) for row in self.candidates() if row['bead_probability']<=max_bead_probability]
        rows=sorted(rows,key=lambda row:row['target_deviation_nm'])
        chosen=[];seen=set()
        for row in rows:
            identity=json.dumps(row['recipe'],sort_keys=True)
            if identity not in seen:chosen.append(row);seen.add(identity)
            if len(chosen)==5:break
        return dict(target_nm=target,max_bead_probability=max_bead_probability,candidates=chosen,
                    method='Observed chemistry templates with process perturbations bounded by each chemistry family; ETR ranking and GB bead screening',
                    interpretation='Model-generated candidate conditions, not experimentally validated recipes. Bead probabilities are not calibrated guarantees.')
