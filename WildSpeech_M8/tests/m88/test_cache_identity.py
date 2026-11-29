"""M8.7→M8.8 identity mismatch regressions. No private data required."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

SRC=Path(__file__).resolve().parents[2]/"src"
sys.path.insert(0,str(SRC))
from wildspeech_m87.contracts import stable_uid
from wildspeech_m88.identity import (
    audit_cache_identity,strict_identity_reconciliation,
)


def toy(path_prefix="", corrupt=None):
    rows=[]
    for split in ("train","test"):
        for k in range(8):
            basename=f"clip_{split}_{k}.wav"
            filename=path_prefix+basename
            rows.append({
                "split":split,"filename":filename,
                "uid":stable_uid(split,filename),
                "subject_id":f"{split}_student_{k%3}",
                "task":("blending","deletion","sentence_repetition")[k%3],
                "expected_text":f"word {k}",
                "item_score":float(k%2) if split=="train" else np.nan,
                "status":"VALID",
            })
    return pd.DataFrame(rows)


class TestCacheIdentity(unittest.TestCase):
    def test_exact_unchanged(self):
        a=toy()
        matched,rep=strict_identity_reconciliation(a,a)
        self.assertEqual(rep["mapping"],"EXACT")
        self.assertEqual(rep["rekeyed"],0)
        self.assertNotIn("cache_original_uid",matched.columns)

    def test_safe_prefix_remap_protects_raw_cache(self):
        original=toy("audio/train_set/")
        official=toy("")
        before=original.uid.copy()
        diagnostics=audit_cache_identity(original,official)
        self.assertEqual(diagnostics["shared_uids"],0)
        self.assertEqual(diagnostics["basename_identity_matches"],len(official))
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(original,official)
        matched,rep=strict_identity_reconciliation(
            original,official,allow_prefix_alias=True)
        self.assertEqual(rep["mapping"],"VERIFIED_FILENAME_DIRECTORY_ALIAS")
        self.assertEqual(rep["rekeyed"],len(original))
        self.assertSetEqual(set(matched.uid),set(official.uid))
        self.assertSetEqual(set(matched.cache_original_uid),set(original.uid))
        pd.testing.assert_series_equal(before,original.uid)

    def test_rejects_wrong_subject_task_prompt_or_training_score(self):
        original=toy("audio/")
        baseline=toy("")
        for col,value in (
            ("subject_id","wrong_student"),
            ("task","blending" if baseline.loc[1,"task"]!="blending" else "deletion"),
            ("expected_text","wrong prompt"),
            ("item_score",.73),
        ):
            changed=baseline.copy()
            changed.loc[1,col]=value
            with self.subTest(column=col),self.assertRaises(RuntimeError):
                strict_identity_reconciliation(original,changed,
                                               allow_prefix_alias=True)

    def test_rejects_nonprefix_filename_or_duplicate_basename(self):
        original=toy("audio/")
        baseline=toy("")
        changed=baseline.copy()
        changed.loc[1,"filename"]="foreign.wav"
        changed.loc[1,"uid"]=stable_uid(changed.loc[1,"split"],"foreign.wav")
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(original,changed,
                                           allow_prefix_alias=True)
        duplicate=baseline.copy()
        duplicate.loc[1,"filename"]=duplicate.loc[0,"filename"]
        duplicate.loc[1,"uid"]=stable_uid(
            duplicate.loc[1,"split"],duplicate.loc[1,"filename"])
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(original,duplicate,
                                           allow_prefix_alias=True)

    def test_rejects_tampered_uid_and_clip_loss(self):
        original=toy("audio/")
        baseline=toy("")
        tampered=original.copy()
        tampered.loc[0,"uid"]="fake_UID"
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(tampered,baseline,
                                           allow_prefix_alias=True)
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(original.iloc[:-1].copy(),baseline,
                                           allow_prefix_alias=True)


if __name__=="__main__":
    unittest.main()
