"""Verify hashes, population/group identities and portable inference without fitting."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from neural_readout import ROOT,load_inputs,predict
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(root=ROOT,device_name='cpu'):
    root=Path(root);m=json.loads((root/'package_manifest.json').read_text())
    for f in m['files']:assert sha(root/f['path'])==f['sha256'],f['path']
    d,Z=load_inputs(root);assert len(d)==1681 and Z.shape==(1681,1024);assert set(d.mobile_ion)=={'Li'}
    g=pd.read_csv(root/'group_registry.csv');assert d.source_record_id.tolist()==g.source_record_id.tolist();assert g.framework_group.nunique()==826 and g.host_component.nunique()==594
    splits=pd.read_csv(root/'locked_outer_splits.csv')
    for scheme,column in [('framework','framework_group'),('host_chemistry','host_component')]:
        groups=dict(zip(g.source_record_id,g[column]));seen=[]
        for fold in range(3):
            s=splits[(splits.scheme==scheme)&(splits.outer_fold==fold)];tr=set(s[s.role=='train'].source_record_id);te=set(s[s.role=='test'].source_record_id)
            assert not {groups[k] for k in tr}&{groups[k] for k in te};seen.extend(te)
        assert sorted(seen)==sorted(d.source_record_id)
    ref=pd.read_csv(root/'data/inference_reference.csv');lookup={s:i for i,s in enumerate(d.source_record_id)};ix=np.array([lookup[s] for s in ref.source_record_id])
    actual=predict(d.iloc[ix],Z[ix],root/'model',device_name)
    np.testing.assert_allclose(actual,ref.prediction_eV,atol=3e-5,rtol=0)
    import models
    models.DEVICE=__import__('torch').device(device_name)
    for family in ['GP','XGBoost','AIGINN']:
        model=models.load(root/f'pretrained/{family}_seed22301');p=model.predict(d.iloc[ix],Z[ix])
        assert np.isfinite(p).all()
        if family=='AIGINN':np.testing.assert_allclose(p,ref.prediction_eV,atol=3e-5,rtol=0)
    return dict(passed=True,files_verified=len(m['files']),records=len(d),framework_groups=826,host_groups=594,device=device_name,max_inference_difference_eV=float(abs(actual-ref.prediction_eV).max()),saved_families_checked=['GP','XGBoost','AIGINN'],training_calls=0,physical_calculations=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();print(json.dumps(verify(device_name=a.device),indent=2))
if __name__=='__main__':main()
