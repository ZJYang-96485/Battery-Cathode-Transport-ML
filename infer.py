"""Infer with one exported all-data model; these seen records are not an accuracy test."""
import argparse
from pathlib import Path
import pandas as pd
from neural_readout import ROOT,load_inputs,predict
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--rows',type=int,default=5);p.add_argument('--output',type=Path);args=p.parse_args()
    d,Z=load_inputs();count=min(len(d),args.rows)
    if count<1:raise SystemExit('--rows must be positive')
    values=predict(d.iloc[:count],Z[:count],device_name=args.device)
    result=pd.DataFrame(dict(source_record_id=d.source_record_id.iloc[:count],sampled_profile_prediction_eV=values,training_record_seen=True))
    print(result.to_string(index=False));print('This is an all-data deployment smoke check, not independent validation.')
    if args.output:result.to_csv(args.output,index=False)
if __name__=='__main__':main()
