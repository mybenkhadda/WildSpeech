"""Fixed GPU arms; cross-fitted response conditioning; controls and residual correction."""
import numpy as np,pandas as pd
from wildspeech_m91.fast import views
from wildspeech_m91.models import fit_predict
from wildspeech_m91.evaluate import split
from .conditioning import build

def fold_predictions(data,c,blocks,tr,va,scheme,seed,device):
    y=data.labels.to_numpy(float);meta=data.train_students
    a,b=views(meta,data.train_clips,tr,va);splits=split(tr,data.groups,scheme,seed)
    u,v,keys=build(c,meta,tr,va,splits,blocks,mode='ability')
    a.update(u);b.update(v)
    # A second nuisance-controlled variant includes duration. Child/random
    # comparison retained; use identical support and regularization.
    nu,nv,_=build(c,meta,tr,va,splits,{k:blocks[k] for k in ('child','random','whole')},mode='nuisance')
    for k in ('cond_child','cond_random','cond_whole'):
        a['nuisance_'+k]=nu[k];b['nuisance_'+k]=nv[k]
    cat=('cat',3,0);ridge=('ridge',100,0)
    def fit(names,spec=ridge,target=None):
        names=tuple(k for k in names if k in a and a[k].shape[1])
        if not names:raise ValueError('No predictor')
        return fit_predict(a,b,y[tr] if target is None else target,names,spec,device,seed)
    p={'M90_safe_catboost':fit(('base',),cat),'ridge_base':fit(('base',)),
       'cat_complexity':fit(('base','complexity'),cat),'ridge_scorefree':fit(('base','structure','complexity','exposure'))}
    anchor=('base','complexity','coverage')
    p['ridge_coverage_control']=fit(anchor)
    p['cat_coverage_control']=fit(anchor,cat)
    p['ridge_item_exposure_control']=fit(anchor+('item_exposure',))
    for k in ('child','random','whole','word','task_phone','event_word'):
        if k not in blocks:continue
        for prefix in ('raw','cond'):
            view=prefix+'_'+k
            p['ridge_'+view]=fit(anchor+(view,))
        p['cat_cond_'+k]=fit(anchor+('cond_'+k,),cat)
    for k in ('child','random','whole','word'):
        name='same_'+k
        if name in a and a[name].shape[1]:
            p['ridge_'+name]=fit(anchor+('item_exposure',name))
    for k in ('child','random','whole'):
        p['ridge_nuisance_'+k]=fit(anchor+('nuisance_cond_'+k,))
    p['ridge_child_random_contrast']=fit(anchor+('contrast',))
    # Prespecified control and correction, base OOF is recomputed fold-locally.
    o=np.full(len(tr),np.nan)
    for i,j in splits:
        aa,bb=views(meta,data.train_clips,tr[i],tr[j])
        o[j]=fit_predict(aa,bb,y[tr[i]],('base',),cat,device,seed)
    if not np.isfinite(o).all():raise RuntimeError('Incomplete OOF residual target')
    r=y[tr]-o
    for k,names in [('control',anchor),('child',anchor+('cond_child',)),('random',anchor+('cond_random',)),('word',anchor+('cond_word',))]:
        if any(name not in a for name in names):continue
        p['residual_'+k]=p['M90_safe_catboost']+.5*fit(names,('ridge',300,0),r)
    return p,keys
