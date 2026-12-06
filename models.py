"""CP22N models: training-partition-only transforms and persisted fit lineage."""
import warnings,gc
import joblib,numpy as np,pandas as pd,torch
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import Ridge,ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,Matern,WhiteKernel
from xgboost import XGBRegressor
from common import *
environment();torch.set_num_threads(1)
DEVICE=torch.device('cpu')
def macro(y,p,g):return float(pd.DataFrame(dict(g=np.asarray(g),e=abs(np.asarray(y)-np.asarray(p)))).groupby('g').e.mean().mean())
def weights(g):
    a=pd.Series(np.asarray(g));w=1/a.map(a.value_counts()).to_numpy(float);return w/w.mean()
def optimizer(obj,initial,bounds):
    r=minimize(obj,initial,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':18,'ftol':1e-6});return r.x,float(r.fun)
class Head(torch.nn.Module):
    def __init__(self,inputs,width,depth,dropout):
        super().__init__();layers=[]
        for i in range(depth):layers.extend([torch.nn.Linear(inputs if i==0 else width,width),torch.nn.SiLU(),torch.nn.Dropout(dropout)])
        layers.append(torch.nn.Linear(width,1));self.net=torch.nn.Sequential(*layers)
    def forward(self,x):return torch.nn.functional.softplus(self.net(x).squeeze(-1))
def make_transform(X,Z,ix,graph):
    t={'phys':StandardScaler().fit(X[ix]),'graph':graph}
    if graph:
        t['zs']=StandardScaler().fit(Z[ix]);zz=t['zs'].transform(Z[ix]);t['pca']=PCA(n_components=min(16,len(ix)-1),svd_solver='randomized',random_state=22300).fit(zz);t['pc']=StandardScaler().fit(t['pca'].transform(zz))
    return t
def transform(t,X,Z):
    x=t['phys'].transform(X)
    if t['graph']:x=np.c_[x,t['pc'].transform(t['pca'].transform(t['zs'].transform(Z)))]
    return x.astype('float32')
def nn_run(m,x,y,w,epochs,seed,decay,valid=None):
    rng=np.random.default_rng(seed);torch.manual_seed(seed);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=decay)
    # Scheduler is driven only by the internal epoch-selection partition.
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=7,factor=.5) if valid else None
    xt=torch.tensor(x,device=DEVICE);yt=torch.tensor(y,dtype=torch.float32,device=DEVICE);wt=torch.tensor(w,dtype=torch.float32,device=DEVICE);best=np.inf;at=1;stale=0;history=[]
    for epoch in range(1,epochs+1):
        m.train()
        for j in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
            opt.zero_grad();loss=(wt[j]*(m(xt[j])-yt[j])**2).mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if valid:
            m.eval()
            with torch.no_grad():p=m(torch.tensor(valid[0],device=DEVICE)).detach().cpu().numpy()
            score=macro(valid[1],p,valid[2]);scheduler.step(score);history.append([epoch,score,float(opt.param_groups[0]['lr'])])
            if score<best-1e-5:best=score;at=epoch;stale=0
            else:stale+=1
            if stale>=16:break
    return (at if valid else epochs),history
CONFIGS={
 'Median':[{}],'Mean':[{}], 'Ridge':[{'alpha':1.},{'alpha':10.},{'alpha':100.}],
 'ElasticNet':[{'alpha':.01,'l1_ratio':.2},{'alpha':.05,'l1_ratio':.7}],
 'RandomForest':[{'n_estimators':160,'max_depth':8,'min_samples_leaf':5,'max_features':.8},{'n_estimators':160,'max_depth':None,'min_samples_leaf':3,'max_features':.7}],
 'KernelRidge':[{'alpha':.1,'gamma':.03},{'alpha':1.,'gamma':.1}],
 'XGBoost':[{'max_depth':dep,'n_estimators':500,'learning_rate':lr,'min_child_weight':mc,'reg_lambda':reg,'reg_alpha':.05,'subsample':.85,'colsample_bytree':.85} for dep,lr,mc,reg in [(1,.04,8,30),(2,.035,5,20),(3,.03,8,15),(4,.025,10,30)]],
 'GP':[{'kernel':'Matern32','ard':False,'noise':.1},{'kernel':'RBF','ard':False,'noise':.1},{'kernel':'Matern32','ard':True,'noise':.15},{'kernel':'Additive_RBF_Matern','ard':False,'noise':.2}],
 'AIGINN':[{'width':32,'depth':2,'dropout':.1,'weight_decay':.001},{'width':64,'depth':2,'dropout':.3,'weight_decay':.01},{'width':32,'depth':3,'dropout':.2,'weight_decay':.01}],
 'PhysicalMLP':[{'width':32,'depth':2,'dropout':.1,'weight_decay':.001},{'width':64,'depth':2,'dropout':.3,'weight_decay':.01}]
}
class Fitted:
    def __init__(self,family,names,config,seed=22301):self.family=family;self.names=names;self.config=config;self.seed=seed
    def fit(self,d,Z,ix,groups,path,context):
        tick=time.monotonic();self.ix=np.asarray(ix);X=d[self.names].to_numpy(float);y=d.target_eV.to_numpy();g=np.asarray(groups);w=weights(g[ix]);self.extra={};self.t=None;self.scaler=None
        if self.family in ['Mean','Median']:self.est=float(np.mean(y[ix]) if self.family=='Mean' else np.median(y[ix]))
        elif self.family in ['AIGINN','PhysicalMLP']:
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=22311).split(ix,groups=g[ix]));a,b=np.asarray(ix)[a],np.asarray(ix)[b];t=make_transform(X,Z,a,self.family=='AIGINN');xx=transform(t,X,Z)
            torch.manual_seed(self.seed);c=self.config;m=Head(xx.shape[1],c['width'],c['depth'],c['dropout']).to(DEVICE);ep,hist=nn_run(m,xx[a],y[a],weights(g[a]),100,self.seed,c['weight_decay'],(xx[b],y[b],g[b]))
            self.t=make_transform(X,Z,ix,self.family=='AIGINN');xx=transform(self.t,X,Z);torch.manual_seed(self.seed);self.est=Head(xx.shape[1],c['width'],c['depth'],c['dropout']).to(DEVICE);nn_run(self.est,xx[ix],y[ix],w,ep,self.seed,c['weight_decay']);self.est.eval()
            self.extra=dict(selected_epochs=ep,epoch_history=hist,epoch_train_ids=d.iloc[a].source_record_id.tolist(),epoch_validation_ids=d.iloc[b].source_record_id.tolist(),backbone_updates=0,trainable_scope='neural readout only',inputs=xx.shape[1])
        elif self.family=='XGBoost':
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=22311).split(ix,groups=g[ix]));a,b=np.asarray(ix)[a],np.asarray(ix)[b]
            e=XGBRegressor(**self.config,objective='reg:squarederror',n_jobs=1,random_state=self.seed,tree_method='hist',early_stopping_rounds=30);e.fit(X[a],y[a],sample_weight=weights(g[a]),eval_set=[(X[b],y[b])],sample_weight_eval_set=[weights(g[b])],verbose=False)
            c=self.config.copy();c['n_estimators']=int(e.best_iteration)+1;self.est=XGBRegressor(**c,objective='reg:squarederror',n_jobs=1,random_state=self.seed,tree_method='hist');self.est.fit(X[ix],y[ix],sample_weight=w,verbose=False)
            self.extra=dict(selected_estimators=c['n_estimators'],epoch_train_ids=d.iloc[a].source_record_id.tolist(),epoch_validation_ids=d.iloc[b].source_record_id.tolist(),early_stop_metric='group-size-weighted RMSE')
        else:
            self.scaler=StandardScaler().fit(X[ix]);xx=self.scaler.transform(X[ix])
            if self.family=='Ridge':self.est=Ridge(**self.config).fit(xx,y[ix],sample_weight=w)
            elif self.family=='ElasticNet':self.est=ElasticNet(**self.config,max_iter=5000,random_state=self.seed).fit(xx,y[ix],sample_weight=w)
            elif self.family=='RandomForest':self.est=RandomForestRegressor(**self.config,n_jobs=1,random_state=self.seed).fit(xx,y[ix],sample_weight=w)
            elif self.family=='KernelRidge':self.est=KernelRidge(kernel='rbf',**self.config).fit(xx,y[ix],sample_weight=w)
            elif self.family=='GP':
                c=self.config;l=np.ones(X.shape[1]) if c['ard'] else 1.
                k=RBF(l,(.1,50.)) if c['kernel']=='RBF' else Matern(l,(.1,50.),nu=1.5)
                if c['kernel']=='Additive_RBF_Matern':k=.5*RBF(1.,(.1,50.))+.5*Matern(1.,(.1,50.),nu=1.5)
                k=ConstantKernel(1.,(.05,30.))*k+WhiteKernel(c['noise'],(1e-4,2.))
                self.est=GaussianProcessRegressor(kernel=k,alpha=1e-6,normalize_y=True,optimizer=None if c.get('fixed',False) else optimizer,random_state=self.seed)
                with warnings.catch_warnings(record=True) as ww:
                    warnings.simplefilter('always');self.est.fit(xx,y[ix])
                self.extra=dict(fitted_kernel=str(self.est.kernel_),kernel_theta=self.est.kernel_.theta.tolist(),log_marginal_likelihood=float(self.est.log_marginal_likelihood_value_),warnings=[str(a.message) for a in ww],weighting='ordinary Gaussian likelihood; no sample weights',predictive_SD='conditional observation SD includes WhiteKernel noise')
            else:raise ValueError(self.family)
        self.meta=dict(version='CP22N_portable_v1',runtime_device=str(DEVICE),context=context,family=self.family,features=self.names,config=self.config,seed=self.seed,training_ids=d.iloc[ix].source_record_id.tolist(),training_groups=sorted(set(g[ix])),transform_fit_ids=d.iloc[ix].source_record_id.tolist(),seconds=time.monotonic()-tick,target='nonspin-PBE sampled-profile max-minus-min range,eV',dataset_sha256=sha(OUT/'data/Dataset_P_Qualified_Profile_Ranges_v1.csv'),**self.extra)
        self.save(path);return self
    def predict(self,d,Z,std=False):
        X=d[self.names].to_numpy(float);s=None
        if self.family in ['Mean','Median']:p=np.full(len(d),self.est)
        elif self.family in ['AIGINN','PhysicalMLP']:
            with torch.no_grad():p=self.est(torch.tensor(transform(self.t,X,Z),device=DEVICE)).detach().cpu().numpy().astype(float)
        elif self.family=='GP':p,s=self.est.predict(self.scaler.transform(X),return_std=True)
        else:p=self.est.predict(self.scaler.transform(X) if self.scaler is not None else X)
        return (p,s) if std else p
    def save(self,path):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        # Every fit, including every inner/learning/acquisition GP, is persisted.
        if self.family in ['AIGINN','PhysicalMLP']:
            torch.save(self.est.state_dict(),path/'weights.pt');joblib.dump(self.t,path/'transform.joblib',compress=3)
        else:joblib.dump(dict(estimator=self.est,scaler=self.scaler),path/'posterior.joblib',compress=3)
        (path/'model.json').write_text(json.dumps(self.meta,indent=2,allow_nan=False)+'\n')
def load(path):
    path=Path(path);s=js(path/'model.json');m=Fitted(s['family'],s['features'],s['config'],s['seed']);m.meta=s;m.scaler=None;m.t=None
    if m.family in ['AIGINN','PhysicalMLP']:
        m.t=joblib.load(path/'transform.joblib');c=m.config;m.est=Head(s['inputs'],c['width'],c['depth'],c['dropout']).to(DEVICE);m.est.load_state_dict(torch.load(path/'weights.pt',map_location='cpu',weights_only=True));m.est.eval()
    else:v=joblib.load(path/'posterior.joblib');m.est=v['estimator'];m.scaler=v['scaler']
    return m
