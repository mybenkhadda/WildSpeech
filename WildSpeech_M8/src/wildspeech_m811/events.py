"""M8.11 auditable acoustic event detection. No item/outcome labels are consumed here.

A free CTC discrepancy is a *candidate* event, never a verified child error.
For missing phones, time bounds are inferred gaps rather than measured speech.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json
from pathlib import Path
import numpy as np

TASKS = ('blending', 'deletion', 'sentence_repetition')
MEL_BANDS, PATCH_FRAMES = 32, 48


def edit_operations(reference, hypothesis):
    """Deterministic Levenshtein traceback incl. indices for inserted/deleted phones."""
    a, b = list(reference), list(hypothesis)
    d = np.zeros((len(a)+1,len(b)+1),dtype=np.int32)
    d[:,0]=np.arange(len(a)+1);d[0,:]=np.arange(len(b)+1)
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+int(a[i-1]!=b[j-1]))
    out=[];i=len(a);j=len(b)
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+int(a[i-1]!=b[j-1]):
            out.append(('match' if a[i-1]==b[j-1] else 'substitution',i-1,j-1));i-=1;j-=1
        elif i and d[i,j]==d[i-1,j]+1:
            out.append(('deletion',i-1,None));i-=1
        else:
            out.append(('insertion',None,j-1));j-=1
    return list(reversed(out))


def free_ctc_spans(logp, blank):
    """Collapse repeated tokens, preserving contiguous nonblank frame spans."""
    ids=np.argmax(np.asarray(logp),axis=1)
    ans=[];last=None
    for i,v in enumerate(ids):
        v=int(v)
        if v!=blank and (v!=last):ans.append({'phone_id':v,'start_frame':i,'end_frame':i+1})
        elif v!=blank and ans and ans[-1]['phone_id']==v:ans[-1]['end_frame']=i+1
        last=v
    return ans


def candidate_events(logp, target_ids, blank, duration_s, response_start_s=0.,
                     response_end_s=None, max_events=4, uid='', task=''):
    """Detect candidate phone edits using FREE decoder and map to original audio seconds.

    Each span is approximate because CTC posterior time is model-frame time.
    Response crop is applied before editing. The entire clip may include an
    adult prompt; caller must propagate child-localization QA metadata.
    """
    x=np.asarray(logp,dtype=np.float32)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid CTC posterior matrix')
    if not (0<=int(blank)<x.shape[1]):raise ValueError('Bad CTC blank')
    if not (0<=response_start_s<float(duration_s)):raise ValueError('Invalid response start')
    end=float(duration_s if response_end_s is None else response_end_s)
    if not response_start_s<end<=float(duration_s)+1e-4:raise ValueError('Invalid response end')
    left=int(np.floor(len(x)*float(response_start_s)/float(duration_s)))
    right=int(np.ceil(len(x)*end/float(duration_s)))
    left=max(0,min(left,len(x)-1));right=max(left+1,min(right,len(x)))
    seg=x[left:right]
    spans=free_ctc_spans(seg,blank)
    pred=[z['phone_id'] for z in spans]
    edits=edit_operations(target_ids,pred) if target_ids else []
    total_seconds=end-float(response_start_s)
    def seconds(frame):return float(response_start_s)+total_seconds*frame/len(seg)
    res=[]
    for kind,ri,pi in edits:
        if kind=='match':continue
        if pi is not None:
            sp=spans[pi];a,b=seconds(sp['start_frame']),seconds(sp['end_frame'])
            conf=float(np.exp(np.clip(seg[sp['start_frame']:sp['end_frame'],sp['phone_id']],-80.,0.)).mean())
            # confidence is model posterior, not probability child made an error
            inferred=False
        else:
            prev=next((spans[p] for typ,r,p in reversed(edits[:edits.index((kind,ri,pi))]) if p is not None),None)
            nxt=next((spans[p] for typ,r,p in edits[edits.index((kind,ri,pi))+1:] if p is not None),None)
            gap=(prev['end_frame'] if prev else 0)+(nxt['start_frame'] if nxt else len(seg))
            mid=.5*gap
            a,b=seconds(max(0.,mid-1.)),seconds(min(len(seg),mid+1.))
            conf=0.;inferred=True
        res.append({'uid':str(uid),'task':str(task),'kind':kind,'reference_index':ri,
                    'hypothesis_index':pi,'reference_phone_id':None if ri is None else int(target_ids[ri]),
                    'hypothesis_phone_id':None if pi is None else int(pred[pi]),
                    'start_s':round(float(a),5),'end_s':round(float(b),5),
                    'posterior_confidence':conf,'inferred_gap':inferred,'human_verified':False})
    # preserve diversity and deterministic temporal coverage; do not use item labels
    res=sorted(res,key=lambda z:(z['start_s'],z['kind']))
    if max_events is not None and len(res)>max_events:
        chosen=np.linspace(0,len(res)-1,max_events).round().astype(int)
        res=[res[i] for i in chosen]
    if not res:
        mid=(float(response_start_s)+end)/2
        res=[{'uid':str(uid),'task':str(task),'kind':'context_no_discrepancy',
             'reference_index':None,'hypothesis_index':None,'reference_phone_id':None,
             'hypothesis_phone_id':None,'start_s':max(float(response_start_s),mid-.35),
             'end_s':min(end,mid+.35),'posterior_confidence':float('nan'),
             'inferred_gap':False,'human_verified':False}]
    return res


def mel_spectrogram(wave,sr=16000):
    import librosa
    if sr<=0 or len(wave)<400:raise ValueError('Short or invalid WAV')
    a=librosa.feature.melspectrogram(y=np.asarray(wave,np.float32),sr=sr,
            n_fft=400,win_length=400,hop_length=160,n_mels=MEL_BANDS,
            fmin=80.,fmax=min(7600.,sr/2.-1),power=2.)
    db=librosa.power_to_db(a,ref=1.)
    return np.clip((db+80.)/80.,0.,1.).astype(np.float32)


def extract_patches(spec,events,sr=16000,width=PATCH_FRAMES):
    """Small uniform patches centered at candidate intervals; no PNG compression."""
    s=np.asarray(spec,dtype=np.float32)
    if s.ndim!=2 or s.shape[0]!=MEL_BANDS:raise ValueError('Bad mel shape')
    patches=[]
    for e in events:
        mid=.5*(float(e['start_s'])+float(e['end_s']))
        c=round(mid*sr/160)
        start=int(c-width//2);stop=start+width
        patch=np.zeros((MEL_BANDS,width),np.float32)
        a=max(0,start);b=min(stop,s.shape[1])
        if b>a:patch[:,a-start:b-start]=s[:,a:b]
        patches.append(patch)
    return np.stack(patches) if patches else np.zeros((0,MEL_BANDS,width),np.float32)


def plot_event_atlas(wave, spec, events, destination, sr=16000, title='Private clip diagnostic'):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    dest=Path(destination);dest.parent.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(2,1,figsize=(12,6),sharex=True,constrained_layout=True)
    tm=np.arange(len(wave))/sr
    ax[0].plot(tm,wave,lw=.35);ax[0].set_ylabel('Amplitude')
    ax[1].imshow(spec,origin='lower',aspect='auto',extent=[0,len(wave)/sr,0,8000],cmap='magma')
    ax[1].set_ylabel('Mel-frequency view (Hz approx.)');ax[1].set_xlabel('Seconds')
    for e in events:
        a=float(e['start_s']);b=float(e['end_s']);b=max(a+.02,b)
        for axy in ax:axy.axvspan(a,b,alpha=.21,color='tab:red')
        ax[0].text(a,ax[0].get_ylim()[1]*.85,str(e['kind'])[:18],rotation=75,fontsize=7)
    fig.suptitle(title[:120]);fig.savefig(dest,dpi=145);plt.close(fig)
    return dest


def atomic_json(path,payload):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(payload,indent=2,default=str));tmp.replace(p)
