"""Recover the ORIGINAL WildSpeech train audio for M8.11 without repeating ASR.

Strict order: explicit path -> already-mounted originals -> optional *targeted*
Zenodo raw-record download. No fabricated waveform from CTC posteriors.
Original student metadata must match the archive member identities.
"""
from __future__ import annotations

import os
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainAudio:
    train_tar: str = ""
    train_audio_dir: str = ""
    source: str = ""
    checked_files: int = 0


def _sample_names(data):
    names = [str(v).replace("\\", "/").lstrip("./") for v in data.train_clips.filename]
    if not names or any(not n or n.startswith("/") or ".." in Path(n).parts for n in names):
        raise ValueError("Invalid original training audio filenames")
    take = sorted({0, len(names) // 4, len(names) // 2, 3 * len(names) // 4, len(names)-1})
    return names, [names[i] for i in take]


def _verify_tar(path, data):
    from wildspeech_m87.audio_io import AudioSource, canonical

    p = Path(path).resolve()
    if not p.is_file() or not tarfile.is_tarfile(p):
        raise ValueError(f"Not an original readable train_audio.tar: {p}")
    src = AudioSource(tar_path=str(p))
    names, subset = _sample_names(data)
    missing = [n for n in names if canonical(n) not in src.index and Path(n).name not in src.alias]
    if missing:
        raise RuntimeError(f"Raw train TAR does not match the official original CSVs: "
                           f"{len(missing)}/{len(names)} filenames missing; examples {missing[:4]}")
    for name in subset:
        src.decode(name)
    return TrainAudio(train_tar=str(p), source="verified original TAR", checked_files=len(names))


def _verify_dir(path, data):
    from wildspeech_m87.audio_io import AudioSource

    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    names, subset = _sample_names(data)
    # Original CSV filename is sometimes 'train_audio/xxx.flac' and sometimes
    # just 'xxx.flac'. Try only well-defined root translations, never UID guesses.
    roots = list(dict.fromkeys([path, path / "train_audio", path.parent]))
    good = []
    for root in roots:
        if not root.is_dir():
            continue
        if all((root / name).is_file() for name in subset):
            good.append(root)
    if not good:
        raise RuntimeError(f"Audio directory exists but cannot resolve original CSV filenames: {path}. "
                           f"Examples: {subset[:3]}")
    selected = good[0]
    src = AudioSource(directory=str(selected))
    for name in subset:
        src.decode(name)
    return TrainAudio(train_audio_dir=str(selected), source="verified original audio directory",
                      checked_files=len(subset))


def _mounted_candidates(workspace, runtime_root, data_root=None, m87_root=None):
    w, r = Path(workspace), Path(runtime_root)
    bases = [w, w / 'WildSpeech', w / 'WildSpeech' / 'data', w / 'data',
             w / 'raw', r, r / 'wildspeech_audio', r / 'zenodo_raw',
             r / 'zenodo_raw_unpacked', r / 'zenodo_raw_unpacked' / 'WildSpeech',
             r / 'wildspeech_drive' / 'WildSpeech_M87_ACCESS' / 'WildSpeech',
             Path('/content/wildspeech_audio'), Path('/content/drive/MyDrive/WildSpeech'),
             Path('/content/drive/MyDrive/WildSpeech_M87_ACCESS/WildSpeech')]
    if data_root: bases += [Path(data_root), Path(data_root).parent]
    if m87_root: bases += [Path(m87_root), Path(m87_root).parent]
    kaggle = Path('/kaggle/input')
    if kaggle.is_dir():
        bases.append(kaggle)
        for d in kaggle.iterdir():
            if d.is_dir():
                bases += [d, d / 'WildSpeech', d / 'data', d / 'train_audio']
                # Kaggle datasets commonly have an extra dataset-name directory.
                for nested in d.iterdir():
                    if nested.is_dir() and len(nested.parts) - len(kaggle.parts) <= 2:
                        bases += [nested, nested / 'WildSpeech', nested / 'train_audio']
    paths = []
    for base in bases:
        if not base.is_dir():
            continue
        paths.append(base / 'train_audio.tar')
        paths.append(base / 'train_audio')
        if base.name == 'train_audio':
            paths.append(base)
    # Resolve symlink aliases to the same original file to avoid false ambiguity.
    seen = set()
    for p in paths:
        try:
            kind = 'tar' if p.is_file() and p.suffix == '.tar' else 'dir' if p.is_dir() else ''
            if not kind:
                continue
            identity = (kind, str(p.resolve()))
            if identity in seen:
                continue
            seen.add(identity)
            yield kind, p
        except OSError:
            continue


def _download_train_only(record_id, destination, token, data, selected_key=''):
    """Download only train_audio.tar (or one ZIP that contains it), never test audio."""
    from wildspeech_m87.zenodo_raw import fetch_record, _download

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    session, record, items = fetch_record(record_id=record_id, token=token or None)
    try:
        name = lambda item: str(item.get('key') or item.get('filename') or '')
        explicit = [item for item in items if selected_key and name(item) == selected_key]
        if selected_key and len(explicit) != 1:
            raise RuntimeError(f"M811_ZENODO_FILE_KEY={selected_key!r} not uniquely found in record {record_id}")
        direct = [item for item in items if Path(name(item)).name == 'train_audio.tar']
        if selected_key:
            choice = explicit[0]
        elif len(direct) == 1:
            choice = direct[0]
        else:
            zips = [item for item in items if Path(name(item)).suffix.lower() == '.zip']
            if len(direct) > 1:
                raise RuntimeError('Multiple original train TARs in Zenodo record; set M811_ZENODO_FILE_KEY')
            if len(zips) != 1:
                hinted = [item for item in zips if any(q in name(item).lower() for q in ('audio', 'raw', 'wildspeech')) and 'test' not in name(item).lower()]
                if len(hinted) == 1:
                    zips = hinted
            if len(zips) != 1:
                raise RuntimeError('Record does not contain one uniquely identifiable train_audio.tar or ZIP. '
                    'Attach the original train TAR or set M811_ZENODO_FILE_KEY. '
                    f'Available record files: {[name(x) for x in items][:35]}')
            choice = zips[0]
        size = int(choice.get('size') or 0)
        archive_name = Path(name(choice)).name
        free = shutil.disk_usage(destination).free
        # For ZIP, room is required for the ZIP plus an uncompressed audio TAR.
        minimum = size + (int(1.5e9) if archive_name.endswith('.zip') else int(.35e9))
        if size and free < minimum:
            raise OSError(f"Not enough runtime disk for original TRAIN audio: free={free/1e9:.2f} GiB; "
                          f"minimum={minimum/1e9:.2f} GiB. Change M811_AUDIO_RECOVERY_DIR.")
        print(f'[M811 audio] Recovering original train audio from Zenodo record {record_id}: '
              f'{archive_name} ({size/1e9:.2f} GB); existing downloaded files are reused.', flush=True)
        archive = _download(session, choice, destination)
    finally:
        session.close()
    if archive.name == 'train_audio.tar':
        return _verify_tar(archive, data)
    if archive.suffix.lower() != '.zip':
        raise RuntimeError(f"Selected file {archive.name} is not original train_audio.tar or a ZIP containing it")
    with zipfile.ZipFile(archive) as z:
        matches = [m for m in z.infolist() if not m.is_dir() and Path(m.filename).name == 'train_audio.tar']
        if len(matches) != 1:
            raise RuntimeError(f"Selected ZIP {archive.name} must contain exactly one train_audio.tar, found {len(matches)}")
        member = matches[0]
        out = destination / 'train_audio.tar'
        if out.is_file() and out.stat().st_size == member.file_size:
            try:
                return _verify_tar(out, data)
            except (RuntimeError, ValueError, OSError):
                # A wrong previously written archive must not be accepted.
                pass
        if shutil.disk_usage(destination).free < member.file_size + 256 * 1024**2:
            raise OSError('Not enough free space to extract train_audio.tar from Zenodo ZIP')
        stage = destination / 'train_audio.partial.tar'
        with z.open(member) as stream, stage.open('wb') as dest:
            shutil.copyfileobj(stream, dest, length=8*1024**2)
        if stage.stat().st_size != member.file_size:
            raise RuntimeError('Unpacked train TAR size differs from ZIP member metadata')
        verified = _verify_tar(stage, data)
        stage.replace(out)
        return TrainAudio(train_tar=str(out), source=f'verified Zenodo ZIP ({archive.name})',
                          checked_files=verified.checked_files)


def resolve_train_audio(data, workspace, runtime_root, *, data_root=None, m87_root=None,
                        train_tar='', train_audio_dir='', auto_fetch=True,
                        record_id='24635291', token='', recovery_dir=None,
                        zenodo_file_key=''):
    """Find/download original audio and fail *before* training on mismatched data.

    No fallback to synthetic spectrograms, WavLM pooling or phone posteriors.
    An explicit source never silently falls back to an unrelated archive.
    """
    if bool(train_tar) and bool(train_audio_dir):
        raise ValueError('Specify only one of M811_TRAIN_TAR and M811_TRAIN_AUDIO_DIR')
    if train_tar:
        return _verify_tar(train_tar, data)
    if train_audio_dir:
        return _verify_dir(train_audio_dir, data)
    verified = []
    rejected = []
    for kind, path in _mounted_candidates(workspace, runtime_root, data_root, m87_root):
        try:
            verified.append((_verify_tar(path, data) if kind == 'tar' else _verify_dir(path, data)))
        except (OSError, ValueError, RuntimeError) as e:
            rejected.append((str(path), str(e)[:220]))
    unique = {(v.train_tar or v.train_audio_dir): v for v in verified}
    if len(unique) == 1:
        return next(iter(unique.values()))
    if len(unique) > 1:
        raise RuntimeError('Multiple distinct verified TRAIN audio sources: '
            f'{list(unique)}. Set M811_TRAIN_TAR or M811_TRAIN_AUDIO_DIR explicitly.')
    if not auto_fetch:
        raise FileNotFoundError('No verified original TRAIN audio found; cached phonetic posteriors '
            'cannot make spectrograms. Set M811_TRAIN_TAR / M811_TRAIN_AUDIO_DIR or '
            'enable M811_AUTO_FETCH_AUDIO=1. Rejected: '+str(rejected[:6]))
    destination = Path(recovery_dir or (Path(runtime_root) / 'wildspeech_audio'))
    try:
        result = _download_train_only(record_id, destination, token, data, zenodo_file_key)
        return TrainAudio(result.train_tar, result.train_audio_dir,
                          'Zenodo '+str(record_id)+' / '+result.source, result.checked_files)
    except Exception as e:
        raise RuntimeError('M8.11 could not recover ORIGINAL TRAIN audio from Zenodo record '
            f'{record_id}: {type(e).__name__}: {e}. Set M811_TRAIN_TAR to a mounted '
            'train_audio.tar, M811_TRAIN_AUDIO_DIR to the original audio directory, '
            'or provide M811_ZENODO_TOKEN for an authorized restricted record. '
            'CTC posteriors are already cached and do not require re-extraction.') from e
