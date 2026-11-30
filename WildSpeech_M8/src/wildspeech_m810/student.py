"""Hierarchical neural student sets and outcome-trained auxiliary loss ablations."""
from __future__ import annotations
import copy
import numpy as np

class StudentNetwork:
    def __init__(self,clip_dim,screen_dim,attention=True):
        import torch
        import torch.nn as nn
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.clip=nn.Sequential(nn.Linear(clip_dim,48),nn.GELU(),
                                        nn.Linear(48,24),nn.GELU())
                self.attention=attention
                self.attn=nn.Sequential(nn.Linear(24,16),nn.Tanh(),nn.Linear(16,1))
                self.task_bias=nn.Parameter(torch.zeros(3))
                self.screen=nn.Sequential(nn.Linear(screen_dim,24),nn.GELU())
                self.fuse=nn.Sequential(nn.Linear(3*48+3+24,96),nn.LayerNorm(96),
                                        nn.GELU(),nn.Dropout(.15),nn.Linear(96,64),nn.GELU())
                self.outcome=nn.Linear(64,1)
                self.theta=nn.Linear(64,3)
                self.tiers=nn.Linear(64,2)
            def forward(self,bags,mask,screen,drop_probability=0.):
                if drop_probability>0 and self.training:
                    mask=mask & (torch.rand_like(mask,dtype=torch.float32)>drop_probability)
                n,t,k,d=bags.shape
                h=self.clip(bags)
                valid=mask.unsqueeze(-1)
                if self.attention:
                    logits=self.attn(h).squeeze(-1)+self.task_bias.reshape(1,3,1)
                    logits=logits.masked_fill(~mask,-1e5)
                    weights=torch.softmax(logits,dim=-1)*mask.float()
                    weights=weights/weights.sum(dim=-1,keepdim=True).clamp_min(1e-9)
                else:
                    weights=mask.float()/mask.float().sum(dim=-1,keepdim=True).clamp_min(1)
                mean=(h*weights.unsqueeze(-1)).sum(dim=2)
                maximum=h.masked_fill(~valid,-1e5).max(dim=2).values
                maximum=torch.where(mask.any(dim=-1).unsqueeze(-1),maximum,0.)
                availability=mask.any(dim=2).float()
                z=self.fuse(torch.cat([mean.flatten(1),maximum.flatten(1),
                            availability,self.screen(screen)],dim=-1))
                return self.outcome(z).squeeze(-1),self.theta(z),self.tiers(z),z
        self.model=Net()


def screen_normalize(train,val):
    import pandas as pd
    a=train.apply(pd.to_numeric,errors="coerce").to_numpy(float)
    b=val.apply(pd.to_numeric,errors="coerce").to_numpy(float)
    median=np.nanmedian(a,axis=0);median=np.where(np.isfinite(median),median,0.)
    sd=np.nanstd(a,axis=0);sd=np.where(np.isfinite(sd)&(sd>.10),sd,1.)
    def process(x):
        missing=(~np.isfinite(x)).astype(np.float32)
        x=np.where(np.isfinite(x),x,median)
        return np.concatenate([np.clip((x-median)/sd,-8,8),missing],axis=1).astype(np.float32)
    return process(a),process(b)


def theta_targets(train,val):
    import pandas as pd
    names=[t+"_theta" for t in ("blending","deletion","sentence_repetition")]
    a=train[names].to_numpy(float);b=val[names].to_numpy(float)
    med=np.nanmedian(a,axis=0);med=np.where(np.isfinite(med),med,0.)
    sd=np.nanstd(a,axis=0);sd=np.where((sd>.1)&np.isfinite(sd),sd,1.)
    def norm(x):
        m=np.isfinite(x);return np.where(m,(np.where(m,x,med)-med)/sd,0.).astype(np.float32),m
    return norm(a),norm(b)


def _objective(net,bags,masks,screen,y,theta,theta_mask,tier_labels,schools,kind="mse",proxy=False):
    import torch
    import torch.nn.functional as F
    pred,th,tiers,z=net(bags,masks,screen)
    theta_err=(th-theta).pow(2)*theta_mask.float()
    aux=theta_err.sum()/theta_mask.float().sum().clamp_min(1.)
    if proxy:return aux,pred
    errors=(pred-y).square()
    loss=errors.mean()+.06*aux
    if kind=="rank":
        if len(pred)>2:
            perm=torch.randperm(len(pred),device=pred.device)
            delta=y-y[perm];eligible=delta.abs()>.45
            if eligible.any():
                margin=(pred-pred[perm])*torch.sign(delta)
                loss=loss+.10*F.softplus(-margin[eligible]).mean()
    elif kind=="ordinal":
        loss=loss+.06*F.binary_cross_entropy_with_logits(tiers,tier_labels)
    elif kind=="groupdro":
        groups=torch.unique(schools)
        gr=torch.stack([errors[schools==g].mean() for g in groups if (schools==g).any()])
        if len(gr)>1:
            # Differentiable smooth worst-school risk; group means remain train-local.
            worst=.35*torch.logsumexp(gr/.35,dim=0)-.35*np.log(len(gr))
            loss=loss+.15*worst
    elif kind=="consistency":
        alt=net(bags,masks,screen,drop_probability=.20)[0]
        loss=loss+.12*(pred-alt).square().mean()
    elif kind!="mse":
        raise ValueError("Unknown auxiliary loss: "+str(kind))
    return loss,pred


def fit_student_net(bag_tr,mask_tr,screen_tr,y_tr,theta_tr,theta_mask,schools,
                    bag_val,mask_val,screen_val,kind="mse",attention=True,
                    seed=42,device="cpu",epochs=36,proxy=False):
    """Train only on outer TRAIN students; internal school-held-out epoch search.

    If proxy=True, optimize theta reconstruction only; derived embeddings
    may safely feed external outcome XGBoost/LightGBM without target leakage.
    """
    import torch
    from sklearn.model_selection import GroupShuffleSplit
    from .representation import seed_everything
    seed_everything(seed)
    torch.set_num_threads(min(torch.get_num_threads(),2))
    all_ids=np.arange(len(y_tr));schools=np.asarray(schools).astype(str)
    if len(np.unique(schools))>=4 and len(y_tr)>=35:
        splitter=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed)
        fit_idx,hold_idx=next(splitter.split(all_ids,groups=schools))
    else:
        perm=np.random.default_rng(seed).permutation(all_ids)
        n_hold=max(1,min(len(all_ids)//4,len(all_ids)-5))
        hold_idx=perm[:n_hold];fit_idx=perm[n_hold:]
    if proxy:
        # Prevent trivial theta reconstruction from screening inputs.
        # The representation MUST learn task theta FROM CLIP SETS ALONE.
        # Raw screening predictors re-enter only in the downstream tree.
        screen_tr=np.zeros_like(screen_tr,dtype=np.float32)
        screen_val=np.zeros_like(screen_val,dtype=np.float32)
        # Pure theta/clip proxy encoder: outcome labels play NO role.
        mean=0.;sd=1.;yy=np.zeros(len(y_tr),dtype=np.float32)
    else:
        mean=float(np.mean(y_tr));sd=float(max(np.std(y_tr),1e-4))
        yy=((np.asarray(y_tr)-mean)/sd).astype(np.float32)
    cut=np.quantile(yy[fit_idx],[1/3,2/3])
    tiers=(yy[:,None]>=cut[None,:]).astype(np.float32)
    school_codes=np.unique(schools,return_inverse=True)[1]
    tensors=[torch.tensor(v,dtype=dtype,device=device) for v,dtype in [
        (bag_tr,torch.float32),(mask_tr,torch.bool),(screen_tr,torch.float32),
        (yy,torch.float32),(theta_tr,torch.float32),(theta_mask,torch.bool),
        (tiers,torch.float32),(school_codes,torch.long)]]
    def train_once(net,which,epochs_local,lr_seed):
        seed_everything(lr_seed)
        net.model.to(device)
        optimizer=torch.optim.AdamW(net.model.parameters(),lr=.001,weight_decay=.025)
        rng=np.random.default_rng(lr_seed)
        for epoch in range(int(epochs_local)):
            net.model.train()
            perm=rng.permutation(which)
            for j in range(0,len(perm),64):
                idx=perm[j:j+64]
                idx=torch.as_tensor(idx,dtype=torch.long,device=device)
                bb,mm,ss,tt,tm,cls,sc=(t[idx] for t in
                       (tensors[0],tensors[1],tensors[2],tensors[4],
                        tensors[5],tensors[6],tensors[7]))
                loss,_=_objective(net.model,bb,mm,ss,tensors[3][idx],tt,tm,cls,sc,kind,proxy=proxy)
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.model.parameters(),3.)
                optimizer.step()
        return net
    max_epochs=int(max(1,epochs));best_epoch=max_epochs
    if max_epochs>5 and len(hold_idx)>=5:
        probe=StudentNetwork(bag_tr.shape[-1],screen_tr.shape[-1],attention=attention)
        opt=torch.optim.AdamW(probe.model.to(device).parameters(),lr=.001,weight_decay=.025)
        hold=torch.as_tensor(hold_idx,device=device)
        rng=np.random.default_rng(seed+127)
        best=float("inf");patience=0
        for ep in range(max_epochs):
            probe.model.train();per=rng.permutation(fit_idx)
            for j in range(0,len(per),64):
                idx=torch.as_tensor(per[j:j+64],device=device)
                loss,_=_objective(probe.model,tensors[0][idx],tensors[1][idx],
                    tensors[2][idx],tensors[3][idx],tensors[4][idx],tensors[5][idx],
                    tensors[6][idx],tensors[7][idx],kind,proxy=proxy)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.model.parameters(),3.)
                opt.step()
            probe.model.eval()
            with torch.no_grad():
                err,_=_objective(probe.model,tensors[0][hold],tensors[1][hold],
                    tensors[2][hold],tensors[3][hold],tensors[4][hold],tensors[5][hold],
                    tensors[6][hold],tensors[7][hold],"mse",proxy=proxy)
                score=float(err.cpu())
            if score<best-1e-4:best=score;best_epoch=ep+1;patience=0
            else:patience+=1
            if patience>=6:break
        # 70%+ minimum training duration to prevent severely undertrained refit.
        best_epoch=max(4,best_epoch)
    seed_everything(seed+888)
    net=StudentNetwork(bag_tr.shape[-1],screen_tr.shape[-1],attention=attention)
    net=train_once(net,all_ids,best_epoch,seed+888)
    def infer(b,m,s):
        net.model.eval();p=[];z=[]
        with torch.no_grad():
            for i in range(0,len(b),256):
                inp=(torch.tensor(v[i:i+256],device=device,dtype=t) for v,t in
                     ((b,torch.float32),(m,torch.bool),(s,torch.float32)))
                pred,_,_,emb=net.model(*inp)
                p.extend(pred.cpu().numpy());z.extend(emb.cpu().numpy())
        return mean+sd*np.asarray(p,float),np.asarray(z,dtype=np.float32)
    tr_pred,tr_emb=infer(bag_tr,mask_tr,screen_tr)
    val_pred,val_emb=infer(bag_val,mask_val,screen_val)
    return tr_pred,val_pred,tr_emb,val_emb,{"epochs":best_epoch,"proxy":bool(proxy),"loss":kind}
