"""GPU prediction models. CPU preprocessing is training-only."""
import numpy as np,pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
VIEWS={
'base':('base',),
'complexity':('base','complexity'),
'structure':('base','structure'),
'exposure':('base','exposure'),
'difficulty':('base','difficulty'),
'proxy':('base','proxy'),
'latent':('base','latent'),
'no_score_calibration':('base','structure','complexity','exposure'),
'calibrated':('base','difficulty','proxy','latent'),
'full':('base','structure','complexity','exposure','difficulty','proxy','latent'),
'full_minus_exposure':('base','structure','complexity','difficulty','proxy','latent'),
'full_minus_proxy':('base','structure','complexity','exposure','difficulty','latent'),
}
# Each model tuple: architecture, ridge penalty / depth, compact dimension.
RIDGE_GRID=[('ridge',a,0) for a in (1,10,100,1000)]
CAT_GRID=[('cat',d,0) for d in (2,3,4)]
COMPACT_GRID=[('ridge',a,d) for a in (10,100) for d in (8,16,32)]+[('pls',100,d) for d in (4,8,16)]
def gpu_check(device='cuda:0'):
    if not torch.cuda.is_available():raise RuntimeError('GPU runtime required; enable CUDA.')
    dev=torch.device(device)
    if dev.index is None:dev=torch.device('cuda:0')
    if dev.index>=torch.cuda.device_count():raise ValueError('Invalid GPU index')
    a=np.arange(30,dtype=float).reshape(10,3)
    for spec in [('ridge',10,0),('cat',2,0)]:
        pred=fit_predict({'base':pd.DataFrame(a[:8])},{'base':pd.DataFrame(a[8:])},np.arange(8.),('base',),spec,dev,42)
        if not np.isfinite(pred).all():raise RuntimeError('GPU preflight failed')
    return dict(device=str(dev),name=torch.cuda.get_device_name(dev),torch=torch.__version__,count=torch.cuda.device_count())

def combine(blocks,names):return pd.concat([blocks[k].add_prefix(k+'__') for k in names],axis=1).replace([np.inf,-np.inf],np.nan)
def gpu_ridge(a,b,y,alpha,device):
    A=torch.as_tensor(a,dtype=torch.float32,device=device);B=torch.as_tensor(b,dtype=torch.float32,device=device)
    y=torch.as_tensor(np.asarray(y),dtype=torch.float32,device=device).reshape(-1,1)
    m=A.mean(0);t=y.mean(0);A=A-m;B=B-m;y=y-t
    if A.shape[1]>A.shape[0]:
        K=A@A.T;K.diagonal().add_(alpha);p=(B@A.T)@torch.linalg.solve(K,y)+t
    else:
        K=A.T@A;K.diagonal().add_(alpha);p=B@torch.linalg.solve(K,A.T@y)+t
    return p.flatten().cpu().numpy().astype(float)

def fit_predict(a,b,y,names,spec,device,seed):
    kind,param,dim=spec
    x=combine(a,names);z=combine(b,names)
    if kind=='cat':
        # Remove all-constant/empty features based on training only.
        keep=x.columns[x.nunique(dropna=True)>1]
        if len(keep)==0:return np.repeat(np.mean(y),len(z))
        m=CatBoostRegressor(task_type='GPU',devices=str(torch.device(device).index or 0),iterations=250,depth=int(param),learning_rate=.035,l2_leaf_reg=20,random_seed=seed,verbose=False,allow_writing_files=False,thread_count=2)
        return m.fit(x[keep],y).predict(z[keep])
    # Equalize total scale of each block before concatenating.
    aa=[];bb=[]
    for name in names:
        prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler())
        A=prep.fit_transform(a[name]);B=prep.transform(b[name])
        if len(names)>1 and name!='base':
            scale=np.sqrt(max(1,A.shape[1])/max(1,a['base'].shape[1]));A/=scale;B/=scale
        aa.append(A);bb.append(B)
    A=np.concatenate(aa,axis=1);B=np.concatenate(bb,axis=1)
    if dim:
        n=min(dim,A.shape[1],len(A)-1)
        if kind=='pls':
            model=PLSRegression(n_components=n,scale=False,max_iter=500)
            model.fit(A,y)
            A=model.transform(A);B=model.transform(B)
        else:
            pca=PCA(n_components=n,random_state=seed);A=pca.fit_transform(A);B=pca.transform(B)
    return gpu_ridge(A,B,y,param,device)
