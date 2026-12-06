"""Run the inherited nested grouped experiment with explicit compute scope."""
import argparse
from pathlib import Path
from common import *
environment()
import models,train
from neural_readout import device
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--family',choices=['AIGINN','GP','XGBoost','Median','Mean','Ridge','ElasticNet','RandomForest','KernelRidge','PhysicalMLP'],default='AIGINN')
    parser.add_argument('--scheme',choices=['host_chemistry','framework'],default='host_chemistry')
    parser.add_argument('--fold',type=int,choices=[0,1,2],default=0);parser.add_argument('--block',choices=['full','BVSE'],default='BVSE');parser.add_argument('--device',choices=['cuda','cpu'],default='cpu');args=parser.parse_args()
    models.DEVICE=device(args.device)
    if args.device=='cuda' and args.family not in ['AIGINN','PhysicalMLP']:raise SystemExit('The GPU path applies to neural readouts; classical controls use CPU.')
    key=f'{args.scheme}_{args.fold}_{args.block}';folder=OUT/'jobs'/key
    inputs=[OUT/n for n in ['data/Dataset_P_Qualified_Profile_Ranges_v1.csv','data/frozen_endpoint_embeddings_v1.npz','group_registry.csv','locked_outer_splits.csv','locked_inner_splits.csv','refinement_feature_blocks.json','models.py','train.py','common.py','run_cv.py']]
    # Separate family folders prevent one model's predictions from replacing another's.
    original=OUT/'jobs'/key;destination=OUT/'runs'/args.family/'jobs'/key
    if original.exists():raise SystemExit('Temporary job path exists. Preserve/review it before running another recipe.')
    def work():
        if destination.exists():raise FileExistsError('Retain the existing run; use a clean output directory before changing a recipe.')
        train.job(args.scheme,args.fold,args.block,[args.family])
        destination.parent.mkdir(parents=True,exist_ok=True)
        original.rename(destination)
    stage(f'CV_{args.family}_{key}_{args.device}',inputs,lambda:sorted(str(p.relative_to(OUT)) for p in destination.rglob('*') if p.is_file()),work)
if __name__=='__main__':main()
