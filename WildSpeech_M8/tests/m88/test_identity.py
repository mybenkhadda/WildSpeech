"""Strict M8.7 cache ↔ official six-CSV clip identity reconciliation tests."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from wildspeech_m87.contracts import stable_uid
from wildspeech_m88.identity import (
    audit_cache_identity, strict_identity_reconciliation,
)


def sample(n=24,cache_prefix="audio/"):
    rows=[]
    for i in range(n):
        split="train" if i%3 else "test"
        basename=f"segment_{i:03}.wav"
        subject=f"student_{i//3:03}"
        task=("blending","deletion","sentence_repetition")[i%3]
        rows.append({
            "uid":stable_uid(split,basename),
            "split":split,
            "filename":basename,
            "subject_id":subject,
            "task":task,
            "expected_text":f"prompt_{i%4}",
            "item_score":float(i%2) if split=="train" else np.nan,
        })
    inventory=pd.DataFrame(rows)
    cached=inventory.copy()
    cached["filename"]=cached.filename.map(lambda s:cache_prefix+s)
    cached["uid"]=[stable_uid(x.split,x.filename) for x in cached.itertuples()]
    cached["status"]="VALID"
    return inventory,cached


class IdentityTests(unittest.TestCase):
    def test_exact_identity(self):
        inventory,_=sample()
        aligned,report=strict_identity_reconciliation(inventory.copy(),inventory)
        self.assertEqual(report["mapping"],"EXACT")
        self.assertEqual(report["rekeyed"],0)
        self.assertSetEqual(set(aligned.uid),set(inventory.uid))

    def test_filename_directory_prefix_requires_explicit_permission(self):
        inv,cache=sample()
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(cache,inv,allow_prefix_alias=False)
        mapped,report=strict_identity_reconciliation(
            cache,inv,allow_prefix_alias=True)
        self.assertEqual(report["mapping"],"VERIFIED_FILENAME_DIRECTORY_ALIAS")
        self.assertEqual(report["rekeyed"],len(inv))
        self.assertEqual(len(mapped),len(inv))
        self.assertSetEqual(set(mapped.uid),set(inv.uid))
        self.assertSetEqual(set(mapped.cache_original_uid),set(cache.uid))
        self.assertTrue(mapped.uid.is_unique)
        # The input and all NPZ key names remain untouched.
        self.assertEqual(cache.uid.iloc[0],
                         stable_uid(cache.split.iloc[0],cache.filename.iloc[0]))

    def test_rejects_wrong_student_even_if_basename_matches(self):
        inv,cache=sample()
        cache.loc[0,"subject_id"]="DIFFERENT_STUDENT"
        with self.assertRaisesRegex(RuntimeError,"do not match"):
            strict_identity_reconciliation(cache,inv,allow_prefix_alias=True)

    def test_rejects_wrong_prompt_and_score(self):
        inv,cache=sample()
        cache.loc[2,"expected_text"]="incorrect prompt"
        with self.assertRaisesRegex(RuntimeError,"expected_text differ"):
            strict_identity_reconciliation(cache,inv,allow_prefix_alias=True)
        inv,cache=sample()
        idx=int(inv.index[inv.split.eq("train")][0])
        cache.loc[idx,"item_score"]=1.0-cache.loc[idx,"item_score"]
        with self.assertRaisesRegex(RuntimeError,"item scores differ"):
            strict_identity_reconciliation(cache,inv,allow_prefix_alias=True)

    def test_rejects_missing_and_duplicated_filename_matches(self):
        inv,cache=sample()
        cache=cache.iloc[:-1].copy()
        with self.assertRaisesRegex(RuntimeError,"do not match"):
            strict_identity_reconciliation(cache,inv,allow_prefix_alias=True)
        inv,cache=sample()
        cache.loc[1,"filename"]=cache.filename.iloc[2]
        cache.loc[1,"uid"]=stable_uid(cache.split.iloc[1],cache.filename.iloc[1])
        with self.assertRaises(RuntimeError):
            strict_identity_reconciliation(cache,inv,allow_prefix_alias=True)

    def test_diagnostic_bounded_and_nonmutating(self):
        inv,cache=sample()
        frozen=cache.copy(deep=True)
        report=audit_cache_identity(cache,inv,preview=2)
        self.assertEqual(report["cache_clips"],len(cache))
        self.assertEqual(report["basename_identity_matches"],len(cache))
        self.assertEqual(report["cache_only_uids"],len(cache))
        self.assertLessEqual(len(report["cache_only_examples"]),2)
        pd.testing.assert_frame_equal(cache,frozen)


if __name__=="__main__":
    unittest.main()
