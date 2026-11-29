"""Regressions for model-ready M8.7 ZIP restoration and safe shard rebuild."""
from __future__ import annotations
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from wildspeech_m88.cache import verify_cache
from wildspeech_m88.restore import (
    processed_cache_status, restore_from_local,
    rebuild_consolidated_from_backup, restore_cached_private_backup,
)


def _test_zip(root: Path, counts=(2, 3), partial_rows=2):
    files={}
    data=[]
    for i,n in enumerate(counts):
        df=pd.DataFrame({
            "uid":[f"train_{i}_{j}" for j in range(n)],
            "split":["train"]*n,
            "filename":[f"{i}_{j}.flac" for j in range(n)],
            "subject_id":[f"subject{i}"]*n,
            "task":["blending"]*n,
            "status":["VALID"]*n,
            "item_score":[float(j%2) for j in range(n)],
        })
        data.append(df)
        stream=io.BytesIO()
        df.to_parquet(stream,index=False)
        stem=f"{i:04d}_phonetic"
        files[f"WildSpeech_M87/speech/shards/{stem}.parquet"]=stream.getvalue()
        files[f"WildSpeech_M87/speech/shards/{stem}.npz"]=b"placeholder npz"
    joined=pd.concat(data,ignore_index=True)
    buffer=io.BytesIO()
    joined.iloc[:partial_rows].to_parquet(buffer,index=False)
    files["WildSpeech_M87/speech/features/phonetic_clip_features_PRIVATE.parquet"]=buffer.getvalue()
    files["WildSpeech_M87/speech/manifests/extraction.json"]=json.dumps({
        "fingerprint":"synthetic-immutable",
        "resolved_phonetic_revision":"pinned-abc",
        "expected":len(joined)
    }).encode()
    entries=[{"path":k,"size":len(v),
              "sha256":hashlib.sha256(v).hexdigest()} for k,v in files.items()]
    manifest={"format":"wildspeech-m87-complete-v1","n_parts":1,
              "contains_raw_audio":False,"files":entries}
    name="M87_COMPLETE_TEST_PART_001_OF_001.zip"
    zip_path=root/name
    with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():z.writestr(k,v)
        z.writestr("M87_PART_MANIFEST.json",json.dumps(manifest))
    index={
        "format":"wildspeech-m87-complete-index-v1",
        "zenodo_draft_id":24639750,
        "parts":[{"file":name,"size":zip_path.stat().st_size,
                  "sha256":hashlib.sha256(zip_path.read_bytes()).hexdigest()}]
    }
    (root/"M87_COMPLETE_TEST_INDEX.json").write_text(json.dumps(index))
    return zip_path,index,joined


class RestoreModelReadyTest(unittest.TestCase):
    def test_recover_incomplete_table_from_verified_archive(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            part,index,expected=_test_zip(folder)
            out=folder/"recovered"
            status=restore_from_local([part],out,index,profile="model",
                                      progress_every=0)
            self.assertEqual(status["profile"],"model")
            self.assertEqual(status["restored"],2)
            self.assertEqual(status["skipped"],4)
            path=out/"WildSpeech_M87"/"speech"
            self.assertEqual(len(list((path/"shards").glob("*"))),0)
            before=processed_cache_status(path,expected_clips=5,
                                          expected_pairs=2,require_shards=False)
            self.assertFalse(before["ready"])
            self.assertEqual(before["feature_rows"],2)
            repaired=rebuild_consolidated_from_backup(
                folder,out,expected_clips=5,expected_pairs=2)
            self.assertEqual(repaired["n_clips"],5)
            self.assertEqual(repaired["n_shards"],2)
            after=processed_cache_status(path,expected_clips=5,
                                         expected_pairs=2,require_shards=False)
            self.assertTrue(after["ready"])
            self.assertEqual(after["feature_rows"],5)
            loaded,info=verify_cache(path,inventory=None,check_pairs=False)
            self.assertSetEqual(set(loaded.uid),set(expected.uid))
            self.assertEqual(info["n_shard_pairs"],0)
            self.assertTrue((path/"features"/
                "M88_ARCHIVED_CONSOLIDATED_ORIGINAL_PRIVATE.parquet").exists())

    def test_fail_if_archive_shards_do_not_cover_expected_count(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            part,index,expected=_test_zip(folder,counts=(2,1))
            out=folder/"recovered"
            restore_from_local([part],out,index,profile="model",progress_every=0)
            with self.assertRaisesRegex(RuntimeError,"do not infer missing|contain|expected"):
                rebuild_consolidated_from_backup(folder,out,expected_clips=5,
                                                 expected_pairs=2)

    def test_zip_reuse_without_token_and_identical_extract(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            part,index,expected=_test_zip(folder,partial_rows=5)
            out=folder/"recovered"
            first=restore_cached_private_backup(folder,out,profile="model")
            second=restore_cached_private_backup(folder,out,profile="model")
            self.assertEqual(first["restored"],2)
            self.assertEqual(second["same"],2)
            self.assertTrue(processed_cache_status(
                out/"WildSpeech_M87"/"speech",expected_clips=5,
                expected_pairs=2,require_shards=False)["ready"])


if __name__=="__main__":
    unittest.main()
