"""Prediction avec le pipeline complet exporte par optimize.py."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from protocol import predict_values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    bundle=joblib.load(a.model)
    df=pd.read_csv(a.input) if a.input.suffix.lower()=='.csv' else pd.read_excel(a.input)
    missing=set(bundle['features'])-set(df.columns)
    if missing:
        raise ValueError(f'Variables manquantes : {sorted(missing)}')
    X=df[bundle['features']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    classification=bundle['target']!='diameter_nm'
    pred,score=predict_values(bundle['pipeline'],X,classification)
    result=pd.DataFrame({'row_id':np.arange(len(df)),'prediction':pred})
    if classification:
        result['decision_score']=score
        result['score_type']='probability_positive' if hasattr(bundle['pipeline'],'predict_proba') else 'SVC_decision_margin'
    a.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.output,index=False,encoding='utf-8-sig')
    print(f'{len(result)} predictions : {a.output}')


if __name__=='__main__':
    main()
