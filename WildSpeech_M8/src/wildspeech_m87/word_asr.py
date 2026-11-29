"""Optional unprompted Qwen3-ASR (Pasketti Word) for localized child speech.

The small Transformers backend is the default for ordinary Kaggle GPUs.
vLLM is an optional accelerated backend and requires qwen-asr[vllm] and a
separate compatible environment. NEVER pass expected text as an ASR prompt.
"""
from __future__ import annotations

import os
import numpy as np
from .phonetic_asr import pinned_revision
from .contracts import WORD_REPO


class WordASR:
    def __init__(self, repo=WORD_REPO, revision="", gpu_memory_utilization=.72,
                 batch_size=4, backend=None, device="cuda:0"):
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise ImportError(
                "Qwen3-ASR is an optional dependency. Install 'qwen-asr' "
                "in a supported fresh environment before RUN_WORD_ASR=True. "
                "Use qwen-asr[vllm] only for the optional vLLM backend."
            ) from exc
        from huggingface_hub import snapshot_download

        self.revision = pinned_revision(repo, revision)
        self.repo = repo
        self.backend = (backend or os.environ.get(
            "WILDSPEECH_WORD_BACKEND", "transformers")).lower()
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

        # Frozen snapshot prevents silent model changes between sessions.
        local = snapshot_download(repo_id=repo, revision=self.revision)

        if self.backend == "transformers":
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            device_map = device if torch.cuda.is_available() else "cpu"
            self.model = Qwen3ASRModel.from_pretrained(
                local,
                dtype=dtype,
                device_map=device_map,
                max_inference_batch_size=self.batch_size,
                max_new_tokens=256,
            )
        elif self.backend == "vllm":
            if not torch.cuda.is_available():
                raise RuntimeError("Qwen3-ASR vLLM requires a compatible CUDA GPU")
            self.model = Qwen3ASRModel.LLM(
                model=local,
                gpu_memory_utilization=float(gpu_memory_utilization),
                max_inference_batch_size=self.batch_size,
                max_new_tokens=256,
            )
        else:
            raise ValueError("backend must be 'transformers' or 'vllm'")

    def transcribe(self, waves, sr=16000):
        if not waves:
            return []
        audio = [(np.asarray(x, np.float32), int(sr)) for x in waves]
        # No expected text, no adult-prompt conditioning. Caller chooses
        # localized child-response segments, not full prompt recordings.
        results = self.model.transcribe(audio=audio, language="English")
        if len(results) != len(audio):
            raise RuntimeError("Qwen3-ASR lost input order")
        return [{
            "word_transcript": str(result.text),
            "word_confidence_available": False,
            "word_revision": self.revision,
        } for result in results]
