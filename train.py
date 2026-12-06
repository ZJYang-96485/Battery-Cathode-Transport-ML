"""Nested comparisons; all candidate models and posterior/preprocessing states retained."""
import argparse,gc
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from common import *
environment()
import models
def data():
    d=pd.read_csv(OUT/'data/Dataset_P_Qualified_Profile_Ranges_v1.csv');z=np.load(OUT/'data/frozen_endpoint_embeddings_v1.npz')['combined'];r=pd.read_csv(OUT/'group_registry.csv');return d,z,r
def split(scheme,fold,d,r):
    g=r.framework_group.to_numpy() if scheme=='framework' else r.host_component.to_numpy()
    if scheme=='deployment':tr=np.arange(len(d));te=np.arange(7);inner=np.full(len(d),-1)
    elif scheme=='alternative':
        a=pd.read_csv(OUT/'alternative_host_group_folds.csv');v=a.set_index('source_record_id').loc[d.source_record_id].fold.to_numpy();tr=np.flatnonzero(v!=fold);te=np.flatnonzero(v==fold);inner=np.full(len(d),-1)
    else:
        a=pd.read_csv(OUT/'locked_outer_splits.csv');a=a[(a.scheme==scheme)&(a.outer_fold==fold)].set_index('source_record_id').loc[d.source_record_id];tr=np.flatnonzero(a.role.to_numpy()=='train');te=np.flatnonzero(a.role.to_numpy()=='test')
        q=pd.read_csv(OUT/'locked_inner_splits.csv');q=q[(q.scheme==scheme)&(q.outer_fold==fold)].set_index('source_record_id');inner=d.source_record_id.map(q.inner_fold).fillna(-1).to_numpy(int)
    if scheme in ['deployment','alternative']:
        for k,(_,b) in enumerate(GroupKFold(2).split(tr,groups=g[tr])):inner[tr[b]]=k
    assert scheme=='deployment' or not set(g[tr])&set(g[te]);return tr,te,inner,g
def job(scheme,fold,block,families=None):
    d,z,r=data();tr,te,inner,g=split(scheme,fold,d,r);names=js(OUT/'refinement_feature_blocks.json')[block];folder=OUT/'jobs'/f'{scheme}_{fold}_{block}';folder.mkdir(parents=True,exist_ok=True)
    families=families or list(models.CONFIGS);rows=[];tuning=[];selection=[];replay=[];oof={};preds={};shap=[]
    y=d.target_eV.to_numpy()
    for fam in families:
        configs=models.CONFIGS[fam];errors=[];innerpred=[]
        if fam not in ['Mean','Median']:
            for ci,c in enumerate(configs):
                oo=np.full(len(d),np.nan)
                for k in range(2):
                    a=tr[inner[tr]!=k];b=tr[inner[tr]==k];assert not set(g[a])&set(g[b])
                    m=models.Fitted(fam,names,c).fit(d,z,a,g,folder/f'inner/{fam}_config{ci}_fold{k}',f'{scheme}/{fold}/{block}/inner{k}/config{ci}');p=m.predict(d.iloc[b],z[b]);oo[b]=p
                    tuning.append(dict(family=fam,config=ci,inner_fold=k,group_MAE_eV=models.macro(y[b],p,g[b]),train_records=len(a),test_records=len(b)));del m;gc.collect()
                errors.append(models.macro(y[tr],oo[tr],g[tr]));innerpred.append(oo)
            ci=int(np.argmin(errors));oof[fam]=innerpred[ci][tr];score=errors[ci]
        else:ci=0;score=None
        selection.append(dict(family=fam,config_index=ci,config=json.dumps(configs[ci]),inner_group_MAE_eV=score))
        pp=[]
        for seed in SEEDS if fam in ['AIGINN','PhysicalMLP'] else SEEDS[:1]:
            path=folder/f'outer/{fam}_seed{seed}';m=models.Fitted(fam,names,configs[ci],seed).fit(d,z,tr,g,path,f'{scheme}/{fold}/{block}/outer');p,s=m.predict(d.iloc[te],z[te],True);m2=models.load(path);pr,sr=m2.predict(d.iloc[te],z[te],True);err=float(np.max(abs(pr-p)));assert err<1e-7
            if s is not None:assert np.max(abs(s-sr))<1e-8
            replay.append(dict(model=fam,seed=seed,max_change=err));pp.append(p)
            for k,ix in enumerate(te):rows.append(dict(scheme=scheme,fold=fold,block=block,model=fam,seed=seed,source_record_id=d.source_record_id.iloc[ix],group=g[ix],actual_eV=y[ix],prediction_eV=p[k],SD_eV=s[k] if s is not None else None))
            if fam=='XGBoost':
                from xgboost import DMatrix
                contrib=m.est.get_booster().predict(DMatrix(d.iloc[tr][names]),pred_contribs=True)
                for n,v in zip(names,np.mean(abs(contrib[:,:-1]),axis=0)):shap.append(dict(feature=n,mean_abs_training_SHAP_eV=v))
            del m,m2;gc.collect()
        preds[fam]=np.mean(pp,axis=0)
        print(json.dumps(dict(job=f'{scheme}/{fold}/{block}',trained=fam,selected=ci)),flush=True)
    if all(k in preds for k in ['XGBoost','GP','AIGINN']):
        keys=['XGBoost','GP','AIGINN'];O=np.column_stack([oof[k] for k in keys]);T=np.column_stack([preds[k] for k in keys]);w=models.weights(g[tr]);f=lambda a:float(np.mean(w*(O@a-y[tr])**2))
        fit=minimize(f,np.ones(3)/3,bounds=[(0,1)]*3,constraints=[dict(type='eq',fun=lambda a:a.sum()-1)],method='SLSQP');assert fit.success
        dump(str(folder.relative_to(OUT))+'/ensemble_weights.json',dict(models=keys,weights=fit.x.tolist(),selection='inner OOF only; nonnegative sum-to-one weighted least squares',outer_test_used=False))
        for label,p in [('Average',T.mean(axis=1)),('InnerStack',T@fit.x)]:
            for k,ix in enumerate(te):rows.append(dict(scheme=scheme,fold=fold,block=block,model=label,seed=0,source_record_id=d.source_record_id.iloc[ix],group=g[ix],actual_eV=y[ix],prediction_eV=p[k],SD_eV=None))
    pd.DataFrame(rows).to_csv(folder/'predictions.csv',index=False);pd.DataFrame(tuning).to_csv(folder/'inner_tuning.csv',index=False);pd.DataFrame(selection).to_csv(folder/'selections.csv',index=False);pd.DataFrame(replay).to_csv(folder/'replay.csv',index=False);pd.DataFrame(shap).to_csv(folder/'training_SHAP.csv',index=False)
    if oof:pd.DataFrame(dict(source_record_id=d.source_record_id.iloc[tr],**oof)).to_csv(folder/'selected_inner_OOF.csv',index=False)
if __name__=='__main__':
    from run_cv import main
    main()
