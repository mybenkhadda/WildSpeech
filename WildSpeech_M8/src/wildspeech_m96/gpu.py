"""Batched torch spectral features on CUDA; audio decode remains on CPU."""
from __future__ import annotations

import numpy as np


def spectral_batch(waves,sr=16000,device="cuda"):
    """Return one fixed-size vector per variable-length child candidate."""
    import torch
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA runtime required for M9.6 GPU acoustic extraction")
    if not waves:return []
    lengths=[len(w) for w in waves]
    if min(lengths)<1:raise ValueError("Empty audio candidate")
    width=max(max(lengths),400)
    values=np.zeros((len(waves),width),dtype=np.float32)
    for i,w in enumerate(waves):values[i,:len(w)]=np.asarray(w,dtype=np.float32)
    with torch.inference_mode():
        x=torch.from_numpy(values).to(device)
        n_fft=400;hop=160
        window=torch.hann_window(n_fft,device=device)
        power=torch.stft(x,n_fft=n_fft,hop_length=hop,window=window,
                         center=False,return_complex=True).abs().square()
        # Only frames entirely inside each candidate are valid.
        nframes=torch.tensor([max(1,1+(n-n_fft)//hop) for n in lengths],device=device)
        index=torch.arange(power.shape[-1],device=device)
        mask=(index[None,:]<nframes[:,None]).to(power.dtype)
        freq=torch.fft.rfftfreq(n_fft,1/sr).to(device)
        energy=power.sum(dim=1).clamp_min(1e-12)
        rms=torch.sqrt(energy/n_fft)
        centroid=(power*freq[None,:,None]).sum(1)/energy
        logpower=torch.log1p(power)
        # Pool fixed spectral bands, then mean and dispersion over valid frames.
        bands=torch.stack([b.mean(dim=1) for b in torch.tensor_split(logpower,16,dim=1)],dim=1)
        feats={"rms":rms,"centroid_hz":centroid}
        for j in range(16):feats[f"band_{j:02d}"]=bands[:,j]
        out=[dict(acoustic_gpu_duration_s=lengths[i]/sr,
                  acoustic_gpu_peak=float(x[i,:lengths[i]].abs().max().item())) for i in range(len(waves))]
        denom=mask.sum(1).clamp_min(1)
        for name,v in feats.items():
            mean=(v*mask).sum(1)/denom
            std=torch.sqrt((((v-mean[:,None])**2)*mask).sum(1)/denom)
            for i in range(len(waves)):
                out[i][f"acoustic_gpu_{name}_mean"]=float(mean[i].item())
                out[i][f"acoustic_gpu_{name}_std"]=float(std[i].item())
    return out
