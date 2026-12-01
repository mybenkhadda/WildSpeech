"""Hierarchical task-conditioned speech MIL. Trains INSIDE each frozen outer fold.

No mean/median feature engineering: CNN learns event features, two levels of
masked attention select events and clips; official item scores are train-only
auxiliary targets. Child-diagnostic predictions are NOT clinical diagnoses.
"""
from __future__ import annotations
from dataclasses import dataclass
import copy,random,os,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .events import TASKS,MEL_BANDS,PATCH_FRAMES
from .cache import shared_patch_store

@dataclass(frozen=True)
class ModelConfig:
    epochs:int=18
    batch_students:int=12
    lr:float=.001
    weight_decay:float=.015
    item_weight:float=.12
    dropout:float=.15
    patience:int=5
    seed:int=42
    num_workers:int=0
    device:str='cuda'


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


class StudentBags(Dataset):
    def __init__(self,metadata,clip_table,cache_root,student_ids,labels=None):
        self.metadata=metadata;self.ids=list(map(str,student_ids));self.root=cache_root
        self.store=shared_patch_store(str(cache_root))
        clip_table=clip_table.copy()
        clip_table.subject_id=clip_table.subject_id.astype(str)
        self.groups={}
        for (uid,task),g in clip_table.groupby(['subject_id','task'],sort=False):
            if task not in TASKS:raise ValueError('Invalid task in cache')
            self.groups[(uid,task)]=g.sort_values('uid')
        self.labels=labels
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        sid=self.ids[i]
        clips=[]
        for task in TASKS:
            rows=[]
            for z in self.groups.get((sid,task),__import__('pandas').DataFrame()).itertuples(index=False):
                patch,mask,kind,confidence=self.store.get(z.shard,z.shard_row)
                n_words=max(1,len(str(z.expected_text).split()))
                w_edits=len(__import__('json').loads(z.word_edits_json)) if z.word_asr_available else 0
                aux=np.asarray([min(w_edits/n_words,2.),float(z.word_asr_available),
                    float(z.child_candidate),float(z.n_discrepancies)/max(1,len(mask)),
                    float(z.n_events)/max(1,len(mask)),float(z.status=='VALID')],np.float32)
                item=float(getattr(z,'item_score',np.nan)) if __import__('pandas').notna(getattr(z,'item_score',np.nan)) else np.nan
                rows.append((patch,mask,kind,confidence,aux,item))
            clips.append(rows)
        return sid,clips,(np.nan if self.labels is None else float(self.labels.loc[sid]))


def collate_bags(batch):
    b=len(batch);c=max(1,max(len(items) for _,groups,_ in batch for items in groups))
    e=next((x[0].shape[0] for _,groups,_ in batch for items in groups for x in items),4)
    p=np.zeros((b,3,c,e,MEL_BANDS,PATCH_FRAMES),np.float16)
    em=np.zeros((b,3,c,e),bool);kind=np.zeros((b,3,c,e),np.int64)
    confidence=np.zeros((b,3,c,e),np.float32)
    cm=np.zeros((b,3,c),bool);aux=np.zeros((b,3,c,6),np.float32)
    item=np.full((b,3,c),np.nan,np.float32)
    ids=[];labels=[]
    for i,(sid,groups,label) in enumerate(batch):
        ids.append(sid);labels.append(label)
        for t,rows in enumerate(groups):
            for j,(x,m,k,conf,a,y) in enumerate(rows):
                p[i,t,j]=x;em[i,t,j]=m;kind[i,t,j]=k
                confidence[i,t,j]=conf
                # Invalid/uncertain recordings retain QA metadata in the private
                # cache, but never contribute learned acoustic event embeddings.
                cm[i,t,j]=bool(np.asarray(m).any())
                aux[i,t,j]=a;item[i,t,j]=y
    return {'ids':ids,'patch':torch.from_numpy(p),'event_mask':torch.from_numpy(em),
            'kind':torch.from_numpy(kind),'confidence':torch.from_numpy(confidence),
            'clip_mask':torch.from_numpy(cm),'clip_aux':torch.from_numpy(aux),
            'item':torch.from_numpy(item),'y':torch.tensor(labels,dtype=torch.float32)}


def screen_arrays(meta_train,meta_val):
    import pandas as pd
    cols=[t+'_theta' for t in TASKS]+['original_sample_rate']
    a=meta_train[cols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    b=meta_val[cols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    med=np.nanmedian(a,axis=0);med=np.where(np.isfinite(med),med,0.)
    sd=np.nanstd(a,axis=0);sd=np.where((sd>.01)&np.isfinite(sd),sd,1.)
    def transform(x):
        mask=(~np.isfinite(x)).astype('float32')
        x=np.where(np.isfinite(x),x,med)
        return np.c_[np.clip((x-med)/sd,-8,8),mask].astype('float32')
    return transform(a),transform(b)


class EventStudentMIL(nn.Module):
    def __init__(self,screen_dim=8,embedding_dim=48,dropout=.15):
        super().__init__()
        self.event_encoder=nn.Sequential(
            nn.Conv2d(1,8,3,padding=1,stride=2),nn.GELU(),
            nn.Conv2d(8,16,3,padding=1,stride=2),nn.GELU(),
            nn.AdaptiveAvgPool2d((2,3)),nn.Flatten(),nn.Linear(96,embedding_dim),nn.LayerNorm(embedding_dim))
        self.kind=nn.Embedding(6,embedding_dim)
        self.conf=nn.Linear(1,embedding_dim)
        self.event_query=nn.Parameter(torch.randn(3,embedding_dim)*.04)
        self.clip_fuse=nn.Sequential(nn.Linear(embedding_dim+6,embedding_dim),nn.GELU(),nn.Dropout(dropout))
        self.item=nn.Linear(embedding_dim,1)
        self.task_item=nn.Linear(embedding_dim,1)
        self.clip_query=nn.Parameter(torch.randn(3,embedding_dim)*.04)
        self.screen=nn.Sequential(nn.Linear(screen_dim,16),nn.GELU())
        self.outcome=nn.Sequential(nn.Linear(3*embedding_dim+3+16,96),nn.LayerNorm(96),
                            nn.GELU(),nn.Dropout(dropout),nn.Linear(96,1))
        self.scale=embedding_dim**-.5
    @staticmethod
    def pool(z,mask,q):
        logits=(z*q).sum(-1)*z.shape[-1]**-.5
        logits=logits.masked_fill(~mask,-1e5)
        weights=torch.softmax(logits,dim=-1)*mask.float()
        weights=weights/weights.sum(dim=-1,keepdim=True).clamp_min(1e-8)
        return (z*weights.unsqueeze(-1)).sum(dim=-2),weights
    def forward(self,b,screen,return_weights=False):
        p=b['patch'];B,T,C,E,F,W=p.shape
        present=b['event_mask'].reshape(-1)
        z=torch.zeros((B*T*C*E,self.event_query.shape[-1]),device=p.device,dtype=torch.float32)
        if bool(present.any()):
            z[present]=self.event_encoder(p.reshape(-1,1,F,W)[present].float())
        z=z.reshape(B,T,C,E,-1)
        z=z+self.kind(b['kind'])+self.conf(b['confidence'].unsqueeze(-1))
        ev_query=self.event_query.reshape(1,3,1,1,-1)
        clip,ew=self.pool(z,b['event_mask'],ev_query)
        clip=self.clip_fuse(torch.cat([clip,b['clip_aux']],dim=-1))
        item_logits=self.item(clip).squeeze(-1)
        task,tw=self.pool(clip,b['clip_mask'],self.clip_query.reshape(1,3,1,-1))
        avail=b['clip_mask'].any(dim=-1).float()
        task_logits=self.task_item(task).squeeze(-1)
        pred=self.outcome(torch.cat([task.flatten(1),avail,self.screen(screen)],dim=-1)).squeeze(-1)
        return (pred,item_logits,task_logits,ew,tw) if return_weights else (pred,item_logits,task_logits)


def _device_batch(b,device):
    return {k:(v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v)
            for k,v in b.items()}


def _epoch(net,loader,opt,screen_by_id,y_mean,y_std,device,item_weight,train):
    net.train(train);losses=[]
    context=torch.enable_grad() if train else torch.no_grad()
    last_status=time.monotonic()
    with context:
        for batch_idx,b in enumerate(loader,1):
            ids=b['ids'];sc=torch.tensor(np.stack([screen_by_id[s] for s in ids]),device=device)
            b=_device_batch(b,device)
            y=(b['y']-y_mean)/y_std
            out,items,task_logits=net(b,sc)
            loss=(out-y).square().mean()
            good=b['clip_mask'] & torch.isfinite(b['item']) & b['event_mask'].any(-1)
            if bool(good.any()):
                loss=loss+item_weight*torch.nn.functional.binary_cross_entropy_with_logits(
                    items[good],b['item'][good].clamp(0.,1.))
            n_good=good.sum(-1)
            task_valid=n_good>0
            if bool(task_valid.any()):
                task_y=torch.nan_to_num(b['item'],nan=0.)*good.float()
                task_y=task_y.sum(-1)/n_good.clamp_min(1).float()
                loss=loss+.03*torch.nn.functional.binary_cross_entropy_with_logits(
                    task_logits[task_valid],task_y[task_valid].clamp(0.,1.))
            if train:
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            losses.append(float(loss.detach().cpu()))
            if time.monotonic()-last_status >= 30:
                print(f'[M811 batch] {"train" if train else "holdout"} '
                      f'{batch_idx}/{len(loader)} | current_loss={losses[-1]:.4f}',flush=True)
                last_status=time.monotonic()
    return float(np.mean(losses))


def train_fold(data,clip_table,cache_root,train_ids,valid_ids,config=ModelConfig(),
               seed=42,audio_only=False):
    """School-held-out epoch selection within outer TRAIN; refit all outer TRAIN.

    Both item_score and outcome_score are used ONLY for outer-train students.
    Validation item labels are masked even though official CSV contains them.
    """
    from sklearn.model_selection import GroupShuffleSplit
    if config.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA selected but unavailable')
    seed_all(seed);device=config.device
    mode='event_only' if audio_only else 'event_screen'
    started=time.monotonic()
    progress_every=max(1,int(os.environ.get('M811_PROGRESS_EVERY','3')))
    train_ids=list(map(str,train_ids));valid_ids=list(map(str,valid_ids))
    if set(train_ids)&set(valid_ids):raise RuntimeError('Outer fold student overlap')
    meta=data.train_students;labels=data.labels
    s_tr,s_val=screen_arrays(meta.loc[train_ids],meta.loc[valid_ids])
    if audio_only:s_tr[:]=0;s_val[:]=0
    school=meta.loc[train_ids].school_id.fillna('UNKNOWN').astype(str).to_numpy()
    if len(set(school))>=4:
        fit,hold=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(train_ids,groups=school))
        inner_scheme='SCHOOL'
    else:
        perm=np.random.default_rng(seed).permutation(len(train_ids));n=max(1,len(perm)//5)
        hold,fit=perm[:n],perm[n:];inner_scheme='STUDENT_FALLBACK'
    train_screen={k:v for k,v in zip(train_ids,s_tr)}
    print(f'[M811 {mode}] outer train={len(train_ids)}, valid={len(valid_ids)}, '
          f'inner fit={len(fit)}, holdout={len(hold)} ({inner_scheme}), '
          f'epochs<={config.epochs}, batch_students={config.batch_students}',flush=True)
    ds_fit=StudentBags(meta,clip_table,cache_root,[train_ids[i] for i in fit],labels)
    ds_hold=StudentBags(meta,clip_table,cache_root,[train_ids[i] for i in hold],labels)
    ds_all=StudentBags(meta,clip_table,cache_root,train_ids,labels)
    # Explicitly remove validation item labels before constructing bags.
    cv=clip_table.copy();cv.loc[cv.subject_id.astype(str).isin(valid_ids),'item_score']=np.nan
    ds_val=StudentBags(meta,cv,cache_root,valid_ids,None)
    def loader(ds,shuffle=False):return DataLoader(ds,batch_size=config.batch_students,
        shuffle=shuffle,collate_fn=collate_bags,num_workers=config.num_workers,pin_memory=device.startswith('cuda'))
    ytrain=labels.loc[train_ids].to_numpy(float);mu=float(ytrain.mean());sd=float(max(ytrain.std(),1e-3))
    best_epoch=config.epochs;best=float('inf');pat=0
    net=EventStudentMIL(screen_dim=s_tr.shape[1],dropout=config.dropout).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    history=[]
    for ep in range(1,config.epochs+1):
        trl=_epoch(net,loader(ds_fit,True),opt,train_screen,mu,sd,device,config.item_weight,True)
        vl=_epoch(net,loader(ds_hold),None,train_screen,mu,sd,device,config.item_weight,False)
        history.append({'epoch':ep,'fit_loss':trl,'inner_holdout_loss':vl})
        if ep==1 or ep%progress_every==0 or ep==config.epochs:
            print(f'[M811 {mode}] select {ep:02d}/{config.epochs:02d} '
                  f'fit_loss={trl:.4f} holdout_loss={vl:.4f} '
                  f'elapsed={time.monotonic()-started:.0f}s',flush=True)
        if vl<best-1e-4:best=vl;best_epoch=ep;pat=0
        else:pat+=1
        if pat>=config.patience:break
    seed_all(seed+987)
    final=EventStudentMIL(screen_dim=s_tr.shape[1],dropout=config.dropout).to(device)
    opt=torch.optim.AdamW(final.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    print(f'[M811 {mode}] refit all outer-training students for {best_epoch} epochs',
          flush=True)
    for ep in range(best_epoch):
        refit_loss=_epoch(final,loader(ds_all,True),opt,train_screen,mu,sd,
                          device,config.item_weight,True)
        if ep==0 or (ep+1)%progress_every==0 or ep+1==best_epoch:
            print(f'[M811 {mode}] refit {ep+1:02d}/{best_epoch:02d} '
                  f'fit_loss={refit_loss:.4f} elapsed={time.monotonic()-started:.0f}s',
                  flush=True)
    val_screen={k:v for k,v in zip(valid_ids,s_val)}
    final.eval();pred=[];diagnostic=[]
    with torch.no_grad():
        for batch in loader(ds_val):
            sid=batch['ids'];sc=torch.tensor(np.stack([val_screen[s] for s in sid]),device=device)
            b=_device_batch(batch,device)
            p,items,task_logits,ew,cw=final(b,sc,return_weights=True)
            abilities=torch.sigmoid(task_logits).cpu().numpy()
            pred.extend(zip(sid,(mu+sd*p.cpu().numpy()).tolist()))
            for i,u in enumerate(sid):
                diagnostic.append({'subject_id':u,
                    'blending_item_ability':float(abilities[i,0]),
                    'deletion_item_ability':float(abilities[i,1]),
                    'sentence_repetition_item_ability':float(abilities[i,2]),
                    'task_attention_entropy':float(
                    -(cw[i].clamp_min(1e-9)*cw[i].clamp_min(1e-9).log()).sum(-1).mean().cpu()),
                    'event_attention_entropy':float(
                    -(ew[i].clamp_min(1e-9)*ew[i].clamp_min(1e-9).log()).sum(-1).mean().cpu())})
    values=dict(pred)
    if set(values)!=set(valid_ids):raise RuntimeError('Incomplete validation predictions')
    print(f'[M811 {mode}] DONE | valid_predictions={len(valid_ids)} '
          f'best_epoch={best_epoch} elapsed={time.monotonic()-started:.0f}s',
          flush=True)
    return np.asarray([values[k] for k in valid_ids],float),{
        'best_epoch':best_epoch,'inner_scheme':inner_scheme,'history':history,
        'student_diagnostics':diagnostic,'item_label_usage':'OUTER_TRAIN_ONLY',
        'audio_only':bool(audio_only)}