"""Query retained CP22N deployment models; graph encoder remains frozen."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import models
from common import ROOT,SEEDS
from neural_readout import device
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['AIGINN','GP','XGBoost'],default='AIGINN');parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--rows',type=int,default=5);args=parser.parse_args()
    dev=device(args.device);models.DEVICE=dev
    if args.family!='AIGINN' and args.device!='cpu':raise SystemExit('GP and the saved XGBoost control use CPU; select --device cpu.')
    d=pd.read_csv(ROOT/'data/Dataset_P_Qualified_Profile_Ranges_v1.csv');z=np.load(ROOT/'data/frozen_endpoint_embeddings_v1.npz')['combined'];count=min(len(d),args.rows)
    if count<1:raise SystemExit('--rows must be positive')
    pp=[]
    for seed in SEEDS if args.family=='AIGINN' else SEEDS[:1]:
        m=models.load(ROOT/f'pretrained/{args.family}_seed{seed}');pp.append(m.predict(d.iloc[:count],z[:count]))
    print(pd.DataFrame(dict(source_record_id=d.source_record_id.iloc[:count],prediction_eV=np.mean(pp,axis=0),seed_SD_eV=np.std(pp,axis=0),training_record_seen=True)).to_string(index=False))
    print('Target: sampled-profile max-minus-min range. These deployment records were seen in training; this is not an accuracy test.')
if __name__=='__main__':main()
