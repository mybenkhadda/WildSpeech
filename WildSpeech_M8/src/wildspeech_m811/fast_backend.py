"""Fast FULL-CV alternative to pixel CNN: supervised spectral-MLP+MIL.

No subsampling students, clips, folds or valid audio events. Numerical log-mel
patches are *deterministically* pooled to 8x8 ONCE, before the frozen CV. Only
label-free audio transforms are cached across folds. The trainable MLP and
both levels of task-conditioned attention are fitted entirely inside each
original outer fold. It is a DIFFERENT model than the pixel CNN and must have
a separate source/config fingerprint; its scores are not interchangeable.
"""
from __future__ import annotations
from dataclasses import dataclass
import json, os, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from .events import TASKS, MEL_BANDS, PATCH_FRAMES
from .cache import shared_patch_store
from .model import EventStudentMIL, screen_arrays, seed_all

POOL_FREQ,POOL_TIME=8,8

class FastFeatureBank:
    """CPU/GPU resident, label-blind time-frequency inputs indexed by student.

    Full clip/item labels are held separately. The outcome and auxiliary item
    losses consume ONLY indices of outer training students; validation item
    labels are replaced with NaN in validation batches.
    """
    def __init__(self, clip_table, cache_root, student_ids, device='cpu'):
        self.ids=list(map(str,student_ids))
        if len(set(self.ids))!=len(self.ids):raise ValueError('Duplicate student identifiers')
        self.id_to_pos={s:i for i,s in enumerate(self.ids)}
        if MEL_BANDS%POOL_FREQ or PATCH_FRAMES%POOL_TIME:
            raise RuntimeError('Patch shape incompatible with 8x8 feature pooling')
        c=clip_table.copy()
        for field in ('uid','subject_id','task','shard','shard_row','status','expected_text','word_edits_json','n_events','n_discrepancies','word_asr_available','child_candidate'):
            if field not in c:raise ValueError('Required private feature field absent: '+field)
        c['subject_id']=c.subject_id.astype(str)
        if c.uid.astype(str).duplicated().any():raise RuntimeError('Duplicate clip UID')
        if not set(c.subject_id).issubset(set(self.ids)):
            raise RuntimeError('Foreign student in event cache')
        if not set(c.task).issubset(set(TASKS)):
            raise RuntimeError('Unknown task in event cache')
        count=c.groupby(['subject_id','task'],observed=True).size()
        self.max_clips=int(max(1,count.max()))
        self.event_limit=int(shared_patch_store(str(cache_root)).get(c.iloc[0].shard,c.iloc[0].shard_row)[0].shape[0])
        n=len(self.ids);T=len(TASKS);C=self.max_clips;E=self.event_limit
        nslots=n*T*C
        # 8x8 is a deterministic spatial average, not per-split learned projection.
        fields={
            'patch':np.zeros((n,T,C,E,POOL_FREQ,POOL_TIME),np.float16),
            'event_mask':np.zeros((n,T,C,E),bool),
            'kind':np.zeros((n,T,C,E),np.int64),
            'confidence':np.zeros((n,T,C,E),np.float32),
            'clip_mask':np.zeros((n,T,C),bool),
            'clip_aux':np.zeros((n,T,C,6),np.float32),
            'item':np.full((n,T,C),np.nan,np.float32),
        }
        store=shared_patch_store(str(cache_root))
        task_to_pos={x:i for i,x in enumerate(TASKS)}
        counters=np.zeros((n,T),np.int32)
        started=time.monotonic()
        for row_num,z in enumerate(c.itertuples(index=False),1):
            i=self.id_to_pos[str(z.subject_id)];t=task_to_pos[str(z.task)]
            j=int(counters[i,t]);counters[i,t]+=1
            patch,mask,kind,confidence=store.get(z.shard,z.shard_row)
            if np.asarray(patch).shape!=(E,MEL_BANDS,PATCH_FRAMES):
                raise RuntimeError('Unexpected patch shape '+str(np.asarray(patch).shape))
            # Masked events do not contain valid acoustic evidence. They are not
            # used for attention, do not produce fake error labels, and cannot
            # influence the prediction via time-frequency features.
            pooled=np.asarray(patch,dtype=np.float32).reshape(
                E,POOL_FREQ,MEL_BANDS//POOL_FREQ,POOL_TIME,PATCH_FRAMES//POOL_TIME
            ).mean(axis=(2,4))
            use=np.asarray(mask,bool)
            pooled[~use]=0
            fields['patch'][i,t,j]=pooled.astype(np.float16)
            fields['event_mask'][i,t,j]=use
            fields['kind'][i,t,j]=np.asarray(kind,np.int64)
            fields['confidence'][i,t,j]=np.nan_to_num(np.asarray(confidence,np.float32))
            fields['clip_mask'][i,t,j]=bool(use.any())
            nwords=max(1,len(str(z.expected_text).split()))
            wedits=len(json.loads(z.word_edits_json)) if bool(z.word_asr_available) else 0
            fields['clip_aux'][i,t,j]=[min(wedits/nwords,2.0),float(z.word_asr_available),
                float(z.child_candidate),float(z.n_discrepancies)/E,
                float(z.n_events)/E,float(z.status=='VALID')]
            v=getattr(z,'item_score',np.nan)
            if pd.notna(v):fields['item'][i,t,j]=float(v)
            if row_num==1 or row_num%2500==0 or row_num==len(c):
                print(f'[M811 FAST bank] {row_num}/{len(c)} clips embedded | '
                      f'elapsed={time.monotonic()-started:.0f}s',flush=True)
        self.device=device
        self.tensors={k:torch.from_numpy(v).to(device=device) for k,v in fields.items()}
        self.shape=(n,T,C,E)
        self.n_valid=int(fields['clip_mask'].sum())
        self.n_event=int(fields['event_mask'].sum())
        print(f'[M811 FAST bank] READY {n} students, {len(c)} clips, '
              f'{self.n_valid} valid clips, {self.n_event} valid events, '
              f'fixed {POOL_FREQ}x{POOL_TIME} spectral grid; device={device}; '
              f'elapsed={time.monotonic()-started:.0f}s',flush=True)

    def select(self, positions, *, training):
        # Fast indexing; NEVER expose validation item labels to model loss.
        sel=torch.as_tensor(positions,dtype=torch.long,device=self.device)
        b={k:v.index_select(0,sel) for k,v in self.tensors.items()}
        if not training:b['item']=torch.full_like(b['item'],float('nan'))
        return b

class FastEventStudentMIL(EventStudentMIL):
    """Trainable time-frequency event encoder; same attention hierarchy as CNN.

    This is a genuine supervised 8x8 spectral MLP fitted independently inside
    each outer training fold, NOT the original pixel-CNN experiment.
    """
    def __init__(self,screen_dim=8,embedding_dim=48,dropout=.15):
        super().__init__(screen_dim=screen_dim,embedding_dim=embedding_dim,dropout=dropout)
        self.event_encoder=nn.Sequential(
            nn.Flatten(),nn.Linear(POOL_FREQ*POOL_TIME,embedding_dim),nn.GELU(),
            nn.Linear(embedding_dim,embedding_dim),nn.LayerNorm(embedding_dim))

    def forward(self,b,screen,return_weights=False):
        p=b['patch'];B,T,C,E,F,W=p.shape
        if (F,W)!=(POOL_FREQ,POOL_TIME):
            raise RuntimeError('FAST backend expects a deterministic 8x8 spectral grid')
        # No expensive GPU->CPU synchronization (present.any()) or masked
        # scatter assignment; all events are projected, then strictly masked.
        z=self.event_encoder(p.reshape(-1,1,F,W).float()).reshape(B,T,C,E,-1)
        z=z+self.kind(b['kind'])+self.conf(b['confidence'].unsqueeze(-1))
        clip,ew=self.pool(z,b['event_mask'],self.event_query.reshape(1,3,1,1,-1))
        clip=self.clip_fuse(torch.cat([clip,b['clip_aux']],dim=-1))
        item_logits=self.item(clip).squeeze(-1)
        task,tw=self.pool(clip,b['clip_mask'],self.clip_query.reshape(1,3,1,-1))
        avail=b['clip_mask'].any(dim=-1).float()
        task_logits=self.task_item(task).squeeze(-1)
        pred=self.outcome(torch.cat([task.flatten(1),avail,self.screen(screen)],dim=-1)).squeeze(-1)
        return (pred,item_logits,task_logits,ew,tw) if return_weights else (pred,item_logits,task_logits)


def _epoch(bank,net,positions,screen,labels,opt,mu,sd,item_weight,batch_size,seed,
           train,*,progress_prefix='',elapsed_origin=None):
    if not len(positions):raise RuntimeError('Empty train/holdout partition')
    net.train(train)
    order=np.random.default_rng(seed).permutation(positions) if train else np.asarray(positions)
    losses=[];last=time.monotonic()
    with torch.enable_grad() if train else torch.no_grad():
        for start in range(0,len(order),batch_size):
            idx=order[start:start+batch_size]
            b=bank.select(idx,training=train)
            sc=screen[torch.as_tensor(idx,device=bank.device)]
            y=(labels[torch.as_tensor(idx,device=bank.device)]-mu)/sd
            out,items,task_logits=net(b,sc)
            loss=(out-y).square().mean()
            if train:
                good=b['clip_mask'] & torch.isfinite(b['item']) & b['event_mask'].any(-1)
                # All-GPU reductions; do not synchronize once/twice per batch
                # with bool(good.any()) or dynamic boolean-indexed targets.
                target=torch.nan_to_num(b['item'],nan=0.0).clamp(0,1)
                item_losses=torch.nn.functional.binary_cross_entropy_with_logits(
                    items,target,reduction='none')
                loss=loss+item_weight*(item_losses*good).sum()/good.sum().clamp_min(1)
                task_valid=good.any(-1)
                task_y=(target*good).sum(-1)/good.sum(-1).clamp_min(1)
                task_losses=torch.nn.functional.binary_cross_entropy_with_logits(
                    task_logits,task_y.clamp(0,1),reduction='none')
                loss=loss+.03*(task_losses*task_valid).sum()/task_valid.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
            # Retain detached GPU scalar; synchronize once at epoch end.
            losses.append(loss.detach())
            if time.monotonic()-last>=30:
                print(f'{progress_prefix} batch {(start//batch_size)+1}/'
                      f'{(len(order)+batch_size-1)//batch_size} '
                      f'loss={float(losses[-1]):.4f} elapsed={time.monotonic()-elapsed_origin:.0f}s',flush=True)
                last=time.monotonic()
    return float(torch.stack(losses).mean().detach().cpu())


def train_fold_fast(data,clip_table,cache_root,train_ids,valid_ids,config,seed=42,
                    audio_only=False,*,bank):
    """Same frozen nested CV, separately fitted audio/screen arms, compact bank.

    No early-stop labels come from the outer validation. Both arms have their
    own independently initialized neural weights and optimizer. FULL remains
    100 original folds and all clips; no screening/subsampling.
    """
    if bank is None:raise RuntimeError('FastFeatureBank must be prepared once before FULL folds')
    mode='event_only_fast' if audio_only else 'event_screen_fast'
    started=time.monotonic();seed_all(seed)
    if config.device!=bank.device:raise RuntimeError('Fast bank/device differs from requested model device')
    train_ids=list(map(str,train_ids));valid_ids=list(map(str,valid_ids))
    if set(train_ids)&set(valid_ids):raise RuntimeError('Student leakage')
    pos=np.asarray([bank.id_to_pos[x] for x in train_ids],np.int64)
    va=np.asarray([bank.id_to_pos[x] for x in valid_ids],np.int64)
    meta=data.train_students
    all_screens=np.zeros((len(bank.ids),8),np.float32)
    s_tr,s_val=screen_arrays(meta.loc[train_ids],meta.loc[valid_ids])
    if audio_only:s_tr[:]=0;s_val[:]=0
    all_screens[pos]=s_tr;all_screens[va]=s_val
    screen=torch.as_tensor(all_screens,device=bank.device)
    all_y=np.zeros(len(bank.ids),np.float32)
    all_y[pos]=data.labels.loc[train_ids].to_numpy(np.float32)
    targets=torch.as_tensor(all_y,device=bank.device)
    ytrain=data.labels.loc[train_ids].to_numpy(float)
    mu=float(ytrain.mean());sd=float(max(ytrain.std(),1e-3))
    schools=meta.loc[train_ids].school_id.fillna('UNKNOWN').astype(str).to_numpy()
    if len(set(schools))>=4:
        fit,hold=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(train_ids,groups=schools))
        inner_scheme='SCHOOL'
    else:
        perm=np.random.default_rng(seed).permutation(len(train_ids));n=max(1,len(perm)//5)
        hold,fit=perm[:n],perm[n:];inner_scheme='STUDENT_FALLBACK'
    fit_pos=pos[fit];hold_pos=pos[hold]
    print(f'[M811 {mode}] fit={len(fit_pos)} hold={len(hold_pos)} '
          f'outer_train={len(pos)} valid={len(va)} '
          f'batch={config.batch_students}, epochs<={config.epochs}',flush=True)
    net=FastEventStudentMIL(dropout=config.dropout).to(bank.device)
    opt=torch.optim.AdamW(net.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    best=float('inf');best_epoch=1;pat=0;history=[]
    for ep in range(1,config.epochs+1):
        tr=_epoch(bank,net,fit_pos,screen,targets,opt,mu,sd,config.item_weight,
                  config.batch_students,seed+ep,True,progress_prefix=f'[M811 {mode} select {ep}]',elapsed_origin=started)
        vl=_epoch(bank,net,hold_pos,screen,targets,None,mu,sd,config.item_weight,
                  config.batch_students,seed+ep,False,progress_prefix=f'[M811 {mode} holdout {ep}]',elapsed_origin=started)
        history.append({'epoch':ep,'fit_loss':tr,'inner_holdout_loss':vl})
        print(f'[M811 {mode}] select {ep}/{config.epochs} fit={tr:.4f} '
              f'holdout={vl:.4f} elapsed={time.monotonic()-started:.0f}s',flush=True)
        if vl<best-1e-4:best=vl;best_epoch=ep;pat=0
        else:pat+=1
        if pat>=config.patience:break
    seed_all(seed+987)
    final=FastEventStudentMIL(dropout=config.dropout).to(bank.device)
    opt=torch.optim.AdamW(final.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    for ep in range(1,best_epoch+1):
        tr=_epoch(bank,final,pos,screen,targets,opt,mu,sd,config.item_weight,
                  config.batch_students,seed+1987+ep,True,
                  progress_prefix=f'[M811 {mode} refit {ep}]',elapsed_origin=started)
        print(f'[M811 {mode}] refit {ep}/{best_epoch} loss={tr:.4f} '
              f'elapsed={time.monotonic()-started:.0f}s',flush=True)
    final.eval();pred=[];diagnostics=[]
    with torch.no_grad():
        for offset in range(0,len(va),config.batch_students):
            ix=va[offset:offset+config.batch_students]
            b=bank.select(ix,training=False)
            ids=[bank.ids[i] for i in ix]
            y,_,task_logits,ew,cw=final(b,screen[torch.as_tensor(ix,device=bank.device)],return_weights=True)
            result=mu+sd*y.detach().cpu().numpy()
            pred.extend(zip(ids,result.tolist()))
            abilities=torch.sigmoid(task_logits).detach().cpu().numpy()
            available=b['clip_mask'].any(-1).detach().cpu().numpy()
            # Do not invent a measured ability when a task has zero usable clips.
            abilities=np.where(available,abilities,np.nan)
            wc=cw.clamp_min(1e-9)
            we=ew.clamp_min(1e-9)
            tc=-(wc*wc.log()).sum(-1).mean(-1).detach().cpu().numpy()
            te=-(we*we.log()).sum(-1).mean((-1,-2)).detach().cpu().numpy()
            for i,sid in enumerate(ids):
                diagnostics.append({'subject_id':sid,
                    'blending_item_ability':float(abilities[i,0]),
                    'deletion_item_ability':float(abilities[i,1]),
                    'sentence_repetition_item_ability':float(abilities[i,2]),
                    'task_attention_entropy':float(tc[i]),
                    'event_attention_entropy':float(te[i])})
    values=dict(pred)
    if set(values)!=set(valid_ids):raise RuntimeError('Incomplete fast fold validation predictions')
    print(f'[M811 {mode}] COMPLETE best_epoch={best_epoch} '
          f'elapsed={time.monotonic()-started:.0f}s',flush=True)
    return np.asarray([values[x] for x in valid_ids],float),{
        'best_epoch':best_epoch,'inner_scheme':inner_scheme,'history':history,
        'student_diagnostics':diagnostics,'item_label_usage':'OUTER_TRAIN_ONLY',
        'audio_only':bool(audio_only),'encoder':'LEARNED_8X8_SPECTRAL_MLP',
        'all_train_clips_used':True,
    }