"""Find exact M8.4/M8.6 frozen reference files in Kaggle private dataset mounts."""
from __future__ import annotations
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import zipfile

REL84 = Path("WildSpeech_M84/phase0")
REL86 = Path("WildSpeech_M86/m0pp/full")
INDEX = "M88_FROZEN_REFERENCES_MANIFEST.json"
CONTRACT = "wildspeech-m88-frozen-references-v1"


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _required(root):
    root = Path(root)
    p0, m86 = root / REL84, root / REL86
    paths = [
        REL84 / "manifests/fold_manifest.json",
        REL84 / "manifests/data_manifest.json",
        REL84 / "folds/folds.parquet",
        REL84 / "parity/M84_RESULTS.json",
        REL86 / "reports/M86_RESULTS.json",
    ]
    missing = [str(p) for p in paths if not (root / p).is_file()]
    if missing:
        return p0, m86, paths, missing
    try:
        m84 = json.loads((p0 / "parity/M84_RESULTS.json").read_text())
        m86info = json.loads((m86 / "reports/M86_RESULTS.json").read_text())
        run84 = m84["reference_run_id"]
        i4, i5 = (m86info["run_ids"][x] for x in ("I4", "I5"))
        paths += [
            REL84 / "runs" / run84 / "oof_predictions_PRIVATE.parquet",
            REL84 / "runs" / run84 / "run_manifest.json",
            REL84 / "runs" / run84 / "metrics.json",
            REL86 / "runs" / i4 / "oof_predictions_PRIVATE.parquet",
            REL86 / "runs" / i5 / "oof_predictions_PRIVATE.parquet",
        ]
        missing = [str(p) for p in paths if not (root / p).is_file()]
    except (KeyError, TypeError, ValueError, OSError) as exc:
        missing = ["Corrupt M84/M86 report: " + str(exc)]
    return p0, m86, paths, missing


def _verify(root, expected_hash):
    root = Path(root)
    p0, m86, paths, missing = _required(root)
    if missing:
        raise FileNotFoundError("Incomplete mounted reference dataset: " + ", ".join(missing))
    fold = json.loads((p0 / "manifests/fold_manifest.json").read_text())
    m84 = json.loads((p0 / "parity/M84_RESULTS.json").read_text())
    m86info = json.loads((m86 / "reports/M86_RESULTS.json").read_text())
    if any(x["fold_hash"] != expected_hash for x in (fold, m84, m86info)):
        raise RuntimeError("M84/M86 frozen-fold hash mismatch: " + str(root))
    oof = p0 / "runs" / m84["reference_run_id"] / "oof_predictions_PRIVATE.parquet"
    if _sha(oof) != m86info["reference_oof_sha256"]:
        raise RuntimeError("Original M84 reference OOF SHA mismatch with M86 report")
    index = root / INDEX
    checked = 0
    if index.is_file():
        doc = json.loads(index.read_text())
        rows = doc.get("files", [])
        if doc.get("contract") != CONTRACT or doc.get("fold_hash") != expected_hash:
            raise RuntimeError("Kaggle private reference manifest does not match M84 folds")
        names = [x["path"] for x in rows]
        if len(names) != 10 or len(set(names)) != 10 or set(names) != {str(p) for p in paths}:
            raise RuntimeError("Kaggle reference manifest does not enumerate the 10 required originals")
        for entry in rows:
            rel = PurePosixPath(entry["path"])
            if rel.is_absolute() or ".." in rel.parts or rel.parts[0] not in ("WildSpeech_M84", "WildSpeech_M86"):
                raise RuntimeError("Unsafe reference manifest path")
            p = root.joinpath(*rel.parts)
            if not p.is_file() or p.stat().st_size != int(entry["size"]):
                raise FileNotFoundError("Missing/changed mounted reference: " + str(p))
            if _sha(p) != entry["sha256"]:
                raise RuntimeError("Mounted private reference failed SHA256: " + str(p))
            checked += 1
    return p0, m86, {"root": str(root), "sha_verified_files": checked, "fold_hash": expected_hash}


def _roots(workspace, input_root):
    roots = []
    def add(path):
        p = Path(path)
        if p.is_dir() and p not in roots:
            roots.append(p)
    add(workspace)
    add("/content/drive/MyDrive")
    add("/kaggle/working")
    input_root = Path(input_root)
    if input_root.is_dir():
        count = 0
        for here, subdirs, filenames in os.walk(input_root):
            path = Path(here)
            depth = len(path.relative_to(input_root).parts)
            if depth > 6:
                subdirs[:] = []
                continue
            count += 1
            if count > 1500:
                print("[M88 refs] Kaggle scan capped at 1,500 directories", flush=True)
                break
            if INDEX in filenames or (path / "WildSpeech_M84").is_dir() or (path / "WildSpeech_M86").is_dir():
                add(path)
            if "fold_manifest.json" in filenames and path.name == "manifests":
                p0 = path.parent
                if p0.name == "phase0" and p0.parent.name == "WildSpeech_M84":
                    add(p0.parent.parent)
            if "M86_RESULTS.json" in filenames and path.name == "reports":
                m86 = path.parent
                if m86.name == "full" and m86.parent.name == "m0pp" and m86.parent.parent.name == "WildSpeech_M86":
                    add(m86.parent.parent.parent)
    return roots


def _extract_zip(path, workspace, expected_hash):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or INDEX not in names:
            raise RuntimeError("Reference ZIP contains duplicates or lacks its manifest")
        doc = json.loads(z.read(INDEX))
        rows = doc.get("files", [])
        if doc.get("contract") != CONTRACT or doc.get("fold_hash") != expected_hash:
            raise RuntimeError("Reference ZIP has incorrect contract or fold hash")
        if len(rows) != 10 or set(names) != {INDEX} | {x["path"] for x in rows}:
            raise RuntimeError("Reference ZIP requires the exact 10 original files")
        if sum(int(x["size"]) for x in rows) > 50 * 1024**2:
            raise RuntimeError("Reference ZIP unexpectedly large")
        staged = []
        for item in rows:
            rel = PurePosixPath(item["path"])
            if rel.is_absolute() or ".." in rel.parts or rel.parts[0] not in ("WildSpeech_M84", "WildSpeech_M86"):
                raise RuntimeError("Unsafe original reference path")
            zi = z.getinfo(item["path"])
            if ((zi.external_attr >> 16) & 0o170000) == 0o120000:
                raise RuntimeError("Symlink in frozen reference archive")
            raw = z.read(item["path"])
            if len(raw) != int(item["size"]) or hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise RuntimeError("Reference ZIP SHA mismatch: " + item["path"])
            staged.append((rel, raw, item["sha256"]))
    target = Path(workspace) / "M88_FROZEN_REFERENCES_PRIVATE"
    target.mkdir(parents=True, exist_ok=True)
    for rel, raw, sha in staged:
        out = target.joinpath(*rel.parts)
        if out.is_file():
            if _sha(out) != sha:
                raise RuntimeError("Conflicting existing M84/M86 reference: " + str(out))
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".partial")
        tmp.write_bytes(raw)
        os.replace(tmp, out)
    (target / INDEX).write_text(json.dumps(doc, indent=2))
    return target


def bootstrap_frozen_references(workspace, expected_fold_hash, input_root="/kaggle/input"):
    """Prefer already-mounted Kaggle folders; otherwise extract verified ZIP.

    Does not regenerate CV folds, change baselines, or silently ignore missing files.
    """
    roots = _roots(workspace, input_root)
    incomplete = []
    for root in roots:
        p0, m86, _, missing = _required(root)
        if not ((root / INDEX).is_file() or (p0 / "manifests/fold_manifest.json").is_file()
                or (m86 / "reports/M86_RESULTS.json").is_file()):
            continue
        if missing:
            incomplete.append((root, "Missing: " + ", ".join(missing)))
            continue
        try:
            return _verify(root, expected_fold_hash)
        except (FileNotFoundError, ValueError, RuntimeError, KeyError) as error:
            incomplete.append((root, str(error)))
    if incomplete:
        for root, error in incomplete:
            print("[M88 refs] Candidate:", root, error[:2000], flush=True)
        raise FileNotFoundError(
            "Kaggle reference folder exists but is incomplete or invalid. "
            "The exact missing/conflicting files are listed above; re-upload is NOT automatically required."
        )
    archives = []
    for root in (Path(input_root), Path("/kaggle/working")):
        if root.is_dir():
            for pattern in ("M88_FROZEN_REFERENCES*.zip", "*/M88_FROZEN_REFERENCES*.zip",
                            "*/*/M88_FROZEN_REFERENCES*.zip"):
                archives += list(root.glob(pattern))
    archives = sorted(set(archives))
    if len(archives) == 1:
        print("[M88 refs] Extracting verified private original archive:", archives[0], flush=True)
        return _verify(_extract_zip(archives[0], workspace, expected_fold_hash), expected_fold_hash)
    if len(archives) > 1:
        raise RuntimeError("Multiple private reference ZIP archives found: " + str(archives))
    raise FileNotFoundError(
        "Cannot find a complete Kaggle M84/M86 input or a frozen-reference ZIP. "
        "Discovered mount roots: " + repr([str(x) for x in roots if str(x).startswith(str(input_root))][:30])
    )
