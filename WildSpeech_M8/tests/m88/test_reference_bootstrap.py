"""Regression tests for Kaggle's unpacked private M84/M86 reference dataset."""
from __future__ import annotations
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wildspeech_m88.reference_bootstrap import bootstrap_frozen_references

FOLD_HASH="6ee0f59c8cf5ea3d8f20f5fd500353419587660e00949ac6f1e6a16e092c9ce1"
INDEX="M88_FROZEN_REFERENCES_MANIFEST.json"
REF="WildSpeech_M84/phase0"
M86="WildSpeech_M86/m0pp/full"


def build(original):
    sha=lambda b:hashlib.sha256(b).hexdigest()
    contents={
        f"{REF}/manifests/fold_manifest.json":json.dumps({"fold_hash":FOLD_HASH}).encode(),
        f"{REF}/manifests/data_manifest.json":b"{}",
        f"{REF}/folds/folds.parquet":b"frozen fold bytes",
        f"{REF}/parity/M84_RESULTS.json":json.dumps({
            "reference_run_id":"ref_test","fold_hash":FOLD_HASH}).encode(),
        f"{REF}/runs/ref_test/oof_predictions_PRIVATE.parquet":b"same reference OOF",
        f"{REF}/runs/ref_test/run_manifest.json":b"{}",
        f"{REF}/runs/ref_test/metrics.json":b"{}",
        f"{M86}/reports/M86_RESULTS.json":json.dumps({
            "fold_hash":FOLD_HASH,
            "reference_oof_sha256":sha(b"same reference OOF"),
            "run_ids":{"I4":"i4_test","I5":"i5_test"},
        }).encode(),
        f"{M86}/runs/i4_test/oof_predictions_PRIVATE.parquet":b"I4 OOF",
        f"{M86}/runs/i5_test/oof_predictions_PRIVATE.parquet":b"I5 OOF",
    }
    index={"contract":"wildspeech-m88-frozen-references-v1","fold_hash":FOLD_HASH,
           "files":[{"path":k,"size":len(v),"sha256":sha(v)}
                    for k,v in contents.items()]}
    for k,v in contents.items():
        p=original/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v)
    (original/INDEX).write_text(json.dumps(index))
    return contents,index


class TestKaggleReferences(unittest.TestCase):
    def test_unpacked_mounted_dataset_with_no_zip(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mounted=root/"kaggle/input/m88-frozen-references-kaggle-private"
            build(mounted)
            p0,m86,qa=bootstrap_frozen_references(root/"workspace",FOLD_HASH,
                                                  root/"kaggle/input")
            self.assertEqual(p0,mounted/REF)
            self.assertEqual(m86,mounted/M86)
            self.assertEqual(qa["sha_verified_files"],10)

    def test_mounted_dataset_nested_extra_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            nested=root/"input/dataset/version/references"
            build(nested)
            p0,m86,qa=bootstrap_frozen_references(root/"workspace",FOLD_HASH,
                                                  root/"input")
            self.assertEqual(p0,nested/REF)
            self.assertEqual(qa["sha_verified_files"],10)

    def test_partial_dataset_reports_missing_i5_not_zip(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); mounted=root/"input/mounted"
            build(mounted)
            (mounted/M86/"runs/i5_test/oof_predictions_PRIVATE.parquet").unlink()
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                with self.assertRaisesRegex(FileNotFoundError,"incomplete or invalid"):
                    bootstrap_frozen_references(root/"workspace",FOLD_HASH,root/"input")
            self.assertIn("i5_test",printed.getvalue())
            self.assertNotIn("Upload M88_FROZEN",printed.getvalue())

    def test_corrupt_sha_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mounted=root/"input/mounted"
            build(mounted)
            # Corrupt the content WITHOUT changing its length, so the
            # SHA-256 check (not the earlier size check) must catch it.
            target=mounted/M86/"runs/i5_test/oof_predictions_PRIVATE.parquet"
            original=target.read_bytes()
            tampered=bytes([original[0]^1])+original[1:]
            assert len(tampered)==len(original) and tampered!=original
            target.write_bytes(tampered)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                with self.assertRaises(FileNotFoundError):
                    bootstrap_frozen_references(root/"workspace",FOLD_HASH,root/"input")
            self.assertIn("SHA256",printed.getvalue())

    def test_changed_file_size_rejected_before_sha(self):
        # A changed file length should fail the fast size gate. It is not
        # evidence that the stronger SHA-256 check was ever reached.
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mounted=root/"input/mounted"
            build(mounted)
            target=mounted/M86/"runs/i5_test/oof_predictions_PRIVATE.parquet"
            target.write_bytes(b"bad")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                with self.assertRaises(FileNotFoundError):
                    bootstrap_frozen_references(root/"workspace",FOLD_HASH,root/"input")
            self.assertIn("Missing/changed mounted reference",printed.getvalue())

    def test_verify_existing_original_zip_instead_of_asking_again(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/"original";contents,index=build(src)
            upload=root/"input/private";upload.mkdir(parents=True)
            archive=upload/"M88_FROZEN_REFERENCES_KAGGLE_PRIVATE.zip"
            with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
                for name,value in contents.items():
                    z.writestr(name,value)
                z.writestr(INDEX,json.dumps(index))
            p0,m86,qa=bootstrap_frozen_references(root/"workspace",FOLD_HASH,
                                                  root/"input")
            self.assertEqual(qa["sha_verified_files"],10)
            self.assertEqual(p0,root/"workspace/M88_FROZEN_REFERENCES_PRIVATE"/REF)


if __name__=="__main__":
    unittest.main()
