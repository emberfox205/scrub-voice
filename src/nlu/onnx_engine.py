"""Zero-PyTorch ONNX Runtime engine for SetFit (bge-micro-v2) + Mahalanobis OOD.

Runtime dependencies ONLY: ``onnxruntime``, ``tokenizers``, ``numpy``.
No ``torch``, ``transformers``, ``sentence_transformers``, ``setfit``, or ``sklearn``
imports occur at runtime, eliminating ~500-750 MB of framework RSS on Raspberry Pi 4.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

try:
    from .mahalanobis_ood import MahalanobisOODDetector
except ImportError:
    from mahalanobis_ood import MahalanobisOODDetector


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


class OnnxSetFitEngine:
    """Self-contained CPU ONNX Runtime inference engine with optional Mahalanobis OOD."""

    def __init__(
        self,
        model_dir: str,
        onnx_filename: Optional[str] = None,
        num_threads: int = 2,
        max_length: int = 128,
        load_mahalanobis: bool = True,
    ) -> None:
        self.model_dir = os.path.abspath(model_dir)
        self.num_threads = max(1, int(num_threads))
        self.max_length = int(max_length)

        # 1. Locate ONNX graph
        if onnx_filename is None:
            for candidate in ("model_int8.onnx", "model_fp32.onnx", "model.onnx"):
                p = os.path.join(self.model_dir, candidate)
                if os.path.exists(p):
                    onnx_filename = candidate
                    break
        if onnx_filename is None:
            raise FileNotFoundError(f"No ONNX model file found in {self.model_dir}")

        self.onnx_path = os.path.join(self.model_dir, onnx_filename)
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(f"ONNX model file not found: {self.onnx_path}")

        # 2. Load Rust-backed HuggingFace tokenizer.json (no transformers import)
        tok_path = os.path.join(self.model_dir, "tokenizer.json")
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"tokenizer.json not found in {self.model_dir}")

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.no_padding()

        # Pad token ID (default 0 for BERT/bge-micro-v2)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.pad_id = 0 if pad_id is None else int(pad_id)

        # 3. Load pure-NumPy linear classification head
        head_path = os.path.join(self.model_dir, "classifier_head.npz")
        if not os.path.exists(head_path):
            raise FileNotFoundError(f"classifier_head.npz not found in {self.model_dir}")

        with np.load(head_path, allow_pickle=False) as head_data:
            self.coef = head_data["coef"].astype(np.float32)
            self.intercept = head_data["intercept"].astype(np.float32)
            self.labels: List[str] = [str(lbl) for lbl in head_data["labels"].tolist()]

        self.normalize_embeddings = False
        meta_path = os.path.join(self.model_dir, "export_metadata.json")
        self.export_metadata: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.export_metadata = json.load(f)
                self.normalize_embeddings = bool(
                    self.export_metadata.get("normalize_embeddings", False)
                )
            except Exception:
                pass

        # 4. Configure ONNX Runtime session (tuned for ARM Cortex-A72 shared L2 cache)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.output_name = self.session.get_outputs()[0].name

        # 5. Load optional Mahalanobis OOD detector
        self.mahalanobis: Optional[MahalanobisOODDetector] = None
        if load_mahalanobis:
            maha_path = os.path.join(self.model_dir, "mahalanobis_ood.npz")
            if os.path.exists(maha_path):
                self.mahalanobis = MahalanobisOODDetector.load(maha_path)

    def _build_single_inputs(self, text: str) -> Dict[str, np.ndarray]:
        enc = self.tokenizer.encode(text)
        input_ids = np.asarray([enc.ids], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
        feed: Dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.asarray([enc.type_ids], dtype=np.int64)
        return feed

    def _build_batch_inputs(self, texts: Sequence[str]) -> Dict[str, np.ndarray]:
        encodings = self.tokenizer.encode_batch(list(texts))
        max_len = max(len(e.ids) for e in encodings)
        bsz = len(encodings)

        input_ids = np.full((bsz, max_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
        token_type_ids = (
            np.zeros((bsz, max_len), dtype=np.int64)
            if "token_type_ids" in self.input_names
            else None
        )

        for i, e in enumerate(encodings):
            n = len(e.ids)
            input_ids[i, :n] = e.ids
            attention_mask[i, :n] = e.attention_mask
            if token_type_ids is not None:
                token_type_ids[i, :n] = e.type_ids

        feed: Dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            feed["token_type_ids"] = token_type_ids
        return feed

    def encode_single(self, text: str) -> np.ndarray:
        """Encode one utterance into a ``(D,)`` float32 embedding with no padding overhead."""
        feed = self._build_single_inputs(text)
        emb = self.session.run([self.output_name], feed)[0][0].astype(np.float32)
        if self.normalize_embeddings:
            norm = float(np.linalg.norm(emb))
            if norm > 1e-12:
                emb = emb / norm
        return emb

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode one or more utterances into ``(N, D)`` float32 embeddings."""
        n = len(texts)
        if n == 0:
            return np.empty((0, self.coef.shape[1]), dtype=np.float32)
        if n == 1:
            return self.encode_single(texts[0])[None, :]

        chunks: List[np.ndarray] = []
        for start in range(0, n, batch_size):
            batch_texts = texts[start : start + batch_size]
            feed = self._build_batch_inputs(batch_texts)
            emb = self.session.run([self.output_name], feed)[0].astype(np.float32)
            chunks.append(emb)

        out = np.concatenate(chunks, axis=0)
        if self.normalize_embeddings:
            norms = np.linalg.norm(out, axis=-1, keepdims=True)
            out = out / np.maximum(norms, 1e-12)
        return out

    def predict_proba_from_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute exact logistic-regression class probabilities from embeddings."""
        emb = np.asarray(embeddings, dtype=np.float32)
        single = emb.ndim == 1
        if single:
            emb = emb[None, :]
        logits = emb @ self.coef.T + self.intercept
        if logits.shape[1] == 2:
            # Binary logistic regression compatibility
            z = logits[:, 0]
            p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
            probs = np.stack([1.0 - p1, p1], axis=-1)
        else:
            probs = _softmax(logits)
        return probs[0] if single else probs

    def predict_single(
        self,
        text: str,
        use_mahalanobis: bool = True,
        mahalanobis_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Single ONNX forward pass returning intent, softmax prob, embedding, and OOD score."""
        emb = self.encode_single(text)
        probs = self.predict_proba_from_embeddings(emb)
        best_idx = int(np.argmax(probs))

        maha_result: Optional[Dict[str, Any]] = None
        if use_mahalanobis and self.mahalanobis is not None:
            maha_result = self.mahalanobis.score(emb, threshold=mahalanobis_threshold)

        return {
            "intent": self.labels[best_idx],
            "confidence": float(probs[best_idx]),
            "probs": probs,
            "embedding": emb,
            "mahalanobis": maha_result,
        }
