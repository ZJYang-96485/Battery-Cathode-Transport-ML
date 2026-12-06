"""Portable CP22N frozen-embedding readout; no DGL or sklearn needed for inference."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
class Head(torch.nn.Module):
    def __init__(self,inputs,width,depth,dropout):
        super().__init__();layers=[]
        for i in range(depth):
            layers.extend([torch.nn.Linear(inputs if i==0 else width,width),torch.nn.SiLU(),torch.nn.Dropout(dropout)])
        layers.append(torch.nn.Linear(width,1));self.net=torch.nn.Sequential(*layers)
    def forward(self,x):return torch.nn.functional.softplus(self.net(x).squeeze(-1))

def device(name):
    selected=torch.device(name)
    if selected.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run check_cuda.py --smoke on the GPU machine. Use --device cpu only for an intentional CPU check.')
    return selected

def load_inputs(root=ROOT):
    import pandas as pd
    root=Path(root);data=pd.read_csv(root/'data/Dataset_P_Qualified_Profile_Ranges_v1.csv')
    with np.load(root/'data/frozen_endpoint_embeddings_v1.npz',allow_pickle=False) as z:
        Z=z['combined'];ids=z['source_record_ids']
    if not np.array_equal(ids,data.source_record_id.to_numpy(str)):raise ValueError('Embedding/record ordering mismatch')
    return data,Z

def apply_transform(frame,Z,t,names):
    X=frame[names].to_numpy(float)
    graph=((Z-t['graph_mean'])/t['graph_scale']-t['pca_mean'])@t['pca_components'].T
    graph=(graph-t['pc_mean'])/t['pc_scale']
    X=(X-t['phys_mean'])/t['phys_scale']
    result=np.c_[X,graph].astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite model inputs')
    return result

def predict(frame,Z,model_dir=None,device_name='cuda'):
    folder=Path(model_dir) if model_dir else ROOT/'model'
    spec=json.loads((folder/'model.json').read_text())
    with np.load(folder/'transform.npz',allow_pickle=False) as f:t={k:f[k] for k in f.files}
    X=apply_transform(frame,Z,t,spec['features']);c=spec['config'];dev=device(device_name)
    net=Head(X.shape[1],c['width'],c['depth'],c['dropout'])
    net.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True),strict=True);net=net.to(dev).eval()
    with torch.inference_mode():p=net(torch.from_numpy(X).to(dev)).cpu().numpy()
    return p
