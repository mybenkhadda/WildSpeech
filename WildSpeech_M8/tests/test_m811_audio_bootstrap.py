"""M8.11 audio recovery contracts: no real audio transfer or network calls."""
from __future__ import annotations
import io
import sys
import tarfile
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wildspeech_m811.audio_bootstrap import resolve_train_audio,_verify_tar


def _wave_bytes():
    buf=io.BytesIO()
    sf.write(buf,np.sin(np.linspace(0,20*np.pi,1600)).astype(np.float32),16000,format='WAV')
    return buf.getvalue()


def _make_tar(path, names):
    wave=_wave_bytes()
    with tarfile.open(path,'w') as tar:
        for name in names:
            obj=tarfile.TarInfo(name)
            obj.size=len(wave)
            tar.addfile(obj,io.BytesIO(wave))
    return path


@pytest.fixture
def dataset():
    return SimpleNamespace(train_clips=pd.DataFrame({'filename':['one.wav','two.wav','three.wav']}))


@pytest.fixture
def audio_source_stub(monkeypatch):
    """Reproduce the key public AudioSource contract without external repo dependency."""
    module=types.ModuleType('wildspeech_m87')
    module.__path__=[]
    audio=types.ModuleType('wildspeech_m87.audio_io')
    def canonical(name): return str(name).replace('\\','/').lstrip('./')
    class AudioSource:
        def __init__(self,tar_path='',directory='',index_path=None):
            self.tar=Path(tar_path) if tar_path else None
            self.directory=Path(directory) if directory else None
            self.index={}
            self.alias={}
            if self.tar:
                with tarfile.open(self.tar) as stream:
                    for member in stream:
                        if member.isfile():self.index[canonical(member.name)]=member
                names={}
                for name in self.index:names.setdefault(Path(name).name,[]).append(name)
                self.alias={k:v[0] for k,v in names.items() if len(v)==1}
        def decode(self,name,sr=16000):
            name=canonical(name)
            if self.tar:
                member=name if name in self.index else self.alias.get(Path(name).name)
                with tarfile.open(self.tar) as stream:
                    f=stream.extractfile(member)
                    if f is None:raise FileNotFoundError(name)
                    raw=f.read()
                wave,original_sr=sf.read(io.BytesIO(raw))
            else:
                wave,original_sr=sf.read(self.directory / name)
            return np.asarray(wave,np.float32),sr,'sha-not-needed',original_sr
    audio.AudioSource=AudioSource
    audio.canonical=canonical
    monkeypatch.setitem(sys.modules,'wildspeech_m87',module)
    monkeypatch.setitem(sys.modules,'wildspeech_m87.audio_io',audio)


def test_mounted_tar_reuses_original_and_downloads_nothing(tmp_path,dataset,audio_source_stub):
    original=tmp_path/'WildSpeech'
    original.mkdir()
    path=_make_tar(original/'train_audio.tar',dataset.train_clips.filename)
    result=resolve_train_audio(dataset,tmp_path,tmp_path/'runtime',auto_fetch=False)
    assert result.train_tar==str(path.resolve())
    assert result.checked_files==3
    assert not result.train_audio_dir


def test_raw_cache_without_tar_does_not_fabricate_audio(tmp_path,dataset,audio_source_stub):
    with pytest.raises(FileNotFoundError,match='cannot make spectrograms'):
        resolve_train_audio(dataset,tmp_path,tmp_path/'runtime',auto_fetch=False)


def test_csv_member_mismatch_fails_before_signal_processing(tmp_path,dataset,audio_source_stub):
    path=_make_tar(tmp_path/'train_audio.tar',['wrong.wav'])
    with pytest.raises(RuntimeError,match='does not match'):
        _verify_tar(path,dataset)


def test_zenodo_zip_extracts_only_train_tar_with_integrity(tmp_path,dataset,audio_source_stub,monkeypatch):
    raw=tmp_path/'train_audio.tar'
    _make_tar(raw,dataset.train_clips.filename)
    archive=tmp_path/'dataset_raw.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.write(raw,arcname='WildSpeech/train_audio.tar')
        z.writestr('metadata/readme.txt','nothing sensitive')
    raw.unlink()
    class FakeSession:
        def close(self):pass
    zen=types.ModuleType('wildspeech_m87.zenodo_raw')
    zen.fetch_record=lambda record_id,token:(FakeSession(),{'id':record_id},[
        {'key':'dataset_raw.zip','size':archive.stat().st_size}])
    zen._download=lambda session,item,destination:archive
    monkeypatch.setitem(sys.modules,'wildspeech_m87.zenodo_raw',zen)
    res=resolve_train_audio(dataset,tmp_path/'absent',tmp_path/'runtime',
                            auto_fetch=True,recovery_dir=tmp_path/'recover')
    assert Path(res.train_tar).is_file()
    assert res.checked_files==3
    assert 'Zenodo' in res.source
    assert not (tmp_path/'recover'/'test_audio.tar').exists()


def test_override_conflict_fail_closed(tmp_path,dataset,audio_source_stub):
    with pytest.raises(ValueError,match='only one'):
        resolve_train_audio(dataset,tmp_path,tmp_path,train_tar='/foo',train_audio_dir='/bar')


def test_saved_complete_event_bank_runs_without_audio(tmp_path,dataset,audio_source_stub,monkeypatch):
    """CTC-only cache is insufficient; *event spectrogram* patches are sufficient."""
    import hashlib,json
    from wildspeech_m811.cache import reuse_complete_event_cache
    ids=['train_a','train_b','train_c']
    official=pd.DataFrame({'uid':ids,'split':['train']*3,
        'filename':dataset.train_clips.filename.tolist(),
        'subject_id':['s1','s2','s3'],'task':['blending']*3,
        'expected_text':['cat']*3})
    contract=types.ModuleType('wildspeech_m87.contracts')
    contract.clip_inventory=lambda data:official
    monkeypatch.setitem(sys.modules,'wildspeech_m87.contracts',contract)
    cache=tmp_path/'event_cache'/'exp1'
    (cache/'shards').mkdir(parents=True)
    clips=official.drop(columns=['split']).assign(shard=['00000']*3,shard_row=[0,1,2],
          status=['VALID']*3,events_json=['[]']*3)
    (cache/'clips_PRIVATE.parquet').write_bytes(b'file-placeholder')
    np.savez_compressed(cache/'shards'/'00000.npz',patches=np.zeros((3,2,32,48),np.float16),
        masks=np.ones((3,2),bool),kinds=np.ones((3,2),np.int16),confidences=np.zeros((3,2),np.float32))
    (cache/'shards'/'00000.parquet').write_bytes(b'file-placeholder')
    (cache/'manifest.json').write_text(json.dumps({'version':'M811_EVENT_CACHE_V1',
        'inventory_uid_sha':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        'config':{'min_valid_fraction':.60},'phone_revision':'x'*40}))
    original_read=pd.read_parquet
    monkeypatch.setattr(pd,'read_parquet',lambda path,*a,**k:clips.copy()
                        if Path(path)==cache/'clips_PRIVATE.parquet' else original_read(path,*a,**k))
    found,frame=reuse_complete_event_cache(dataset,tmp_path/'event_cache')
    assert found==cache and frame.uid.tolist()==ids
    (cache/'shards'/'00000.npz').unlink()
    found,frame=reuse_complete_event_cache(dataset,tmp_path/'event_cache')
    assert found is None and frame is None
