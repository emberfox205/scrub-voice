"""Edge Voice-to-Intent Pipeline for Raspberry Pi 4 (ARM Cortex-A72) and Linux workstations.

Supports zero-PyTorch ONNX INT8 / FP32 inference with embedding-space Mahalanobis
distance Out-of-Domain (OOD) detection, plus optional legacy PyTorch SetFit fallback.

Compliant with: schemas/command_schema.json (Draft 2020-12)
Components:
  1. Lexical Normalizer (normalizer.py)
  2. Single-Pass Intent Classifier (ONNX INT8 bge-micro-v2 + pure-NumPy head)
     + Embedding-Space Mahalanobis Distance OOD Gate (mahalanobis_ood.py)
  3. Deterministic Slot Extractor & Safety Gatekeeper (slot_extractor.py)
  4. Validated 10-Key Production JSON Command Envelope
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jsonschema
import numpy as np

# Support both absolute and relative module imports
try:
    from nlu.normalizer import LexicalNormalizer
    from nlu.slot_extractor import SlotExtractor
except ImportError:
    try:
        from src.nlu.normalizer import LexicalNormalizer
        from src.nlu.slot_extractor import SlotExtractor
    except ImportError:
        from .normalizer import LexicalNormalizer
        from .slot_extractor import SlotExtractor

logger = logging.getLogger(__name__)

# Enforce strict offline execution
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


# Canonical mapping from SetFit monitor labels to schemas/command_schema.json intents
MODEL_TO_SCHEMA_INTENT: Dict[str, str] = {
    "ZOOM_IN": "zoom_display",
    "ZOOM_OUT": "zoom_display",
    "SLICE_NEXT": "navigate_slice",
    "SLICE_PREV": "navigate_slice",
    "GOTO_SLICE": "navigate_slice",
    "IMAGE_OPEN": "open_scan",
    "IMAGE_CLOSE": "close_scan",
    "VIEW_RESET": "reset_camera",
    "PAN": "move_camera",
    "LOG_EVENT": "log_event",
    "CONTRAST_SET": "open_scan",
    "OUT_OF_SCOPE": "unknown",
    # Pass-through for canonical names
    "pick_tool": "pick_tool",
    "park_arm": "park_arm",
    "clear_emergency": "clear_emergency",
    "halt_emergency": "halt_emergency",
    "open_scan": "open_scan",
    "close_scan": "close_scan",
    "zoom_display": "zoom_display",
    "navigate_slice": "navigate_slice",
    "log_event": "log_event",
    "move_camera": "move_camera",
    "tilt_camera": "tilt_camera",
    "reset_camera": "reset_camera",
    "unknown": "unknown",
}

EMERGENCY_HALT_PHRASES = ("emergency stop", "halt robot", "freeze", "hard stop")
EMERGENCY_CLEAR_PHRASES = ("emergency clear", "clear area", "back off", "evacuate")


def check_emergency_override(raw_text: str) -> Optional[str]:
    """Safety-critical emergency fast path (never blocked by OOD gating)."""
    text_lower = raw_text.strip().lower()
    if text_lower == "halt" or any(k in text_lower for k in EMERGENCY_HALT_PHRASES):
        return "halt_emergency"
    if any(k in text_lower for k in EMERGENCY_CLEAR_PHRASES):
        return "clear_emergency"
    return None


def apply_safety_and_canonical_rules(
    raw_text: str,
    predicted_label: str,
    confidence: float,
    mahalanobis_rejected: bool = False,
) -> Tuple[str, float]:
    """Applies medical safety overrides and maps model labels to schema intents."""
    # Deterministic Emergency Overrides (Safety-critical; highest priority)
    emerg = check_emergency_override(raw_text)
    if emerg is not None:
        return emerg, 1.0

    # Embedding-space Mahalanobis OOD rejection blocks non-emergency intents
    if mahalanobis_rejected:
        return "unknown", confidence

    text_lower = raw_text.strip().lower()

    # Deterministic Tool Handling & Robotics Overrides
    if any(k in text_lower for k in ["park arm", "standby robot", "retract arm", "dock arm"]):
        return "park_arm", 1.0
    if any(k in text_lower for k in ["hand", "pass", "give", "bring"]) and any(
        t in text_lower
        for t in ["scalpel", "blade", "scissors", "clamp", "hemostat", "forceps", "tweezers", "tweezer"]
    ):
        return "pick_tool", max(confidence, 0.95)

    # Camera Overrides
    if "tilt" in text_lower or "pitch" in text_lower or "yaw" in text_lower:
        return "tilt_camera", max(confidence, 0.90)
    if ("camera" in text_lower or "wand" in text_lower) and any(
        d in text_lower for d in ["left", "right", "up", "down", "forward", "backward"]
    ):
        return "move_camera", max(confidence, 0.90)

    # Canonical mapping from SetFit model label
    canonical = MODEL_TO_SCHEMA_INTENT.get(predicted_label, predicted_label.lower())
    return canonical, confidence


class VoiceToIntentPipeline:
    """Production Edge Voice-to-Intent Pipeline producing validated JSON commands."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        base_dir: Optional[str] = None,
        dict_dir: Optional[str] = None,
        schema_path: Optional[str] = None,
        num_threads: int = 2,
        backend: str = "auto",
        enable_mahalanobis: bool = True,
        mahalanobis_threshold: Optional[float] = None,
        softmax_threshold: float = 0.65,
    ):
        """Initialize the edge pipeline with ONNX INT8 (default) or PyTorch fallback.

        Args:
            model_dir: Path to the ONNX bundle or PyTorch SetFit model directory.
            base_dir: Root directory of the nlu module package.
            dict_dir: Directory containing clinical dictionary JSONs.
            schema_path: Path to command_schema.json.
            num_threads: CPU threads for ONNX Runtime / PyTorch inference.
            backend: One of ``"auto"``, ``"onnx_int8"``, ``"onnx_fp32"``, ``"pytorch"``.
            enable_mahalanobis: Enable embedding-space Mahalanobis OOD gating.
            mahalanobis_threshold: Optional override for saved Mahalanobis threshold.
            softmax_threshold: Softmax confidence threshold for ``EXECUTE`` status.
        """
        self.base_dir = base_dir or str(Path(__file__).resolve().parent)
        self.dict_dir = dict_dir or os.path.join(self.base_dir, "dictionaries")
        self.num_threads = max(1, int(num_threads))
        self.requested_backend = backend.lower().strip()
        self.enable_mahalanobis = bool(enable_mahalanobis)
        self.mahalanobis_threshold = mahalanobis_threshold
        self.softmax_threshold = float(softmax_threshold)
        self.last_diagnostics: Dict[str, Any] = {}

        # 1. Initialize Normalizer and Slot Extractor
        self.normalizer = LexicalNormalizer(dict_dir=self.dict_dir)
        self.slot_extractor = SlotExtractor(dict_dir=self.dict_dir)

        # 2. Locate & Load JSON Schema
        if schema_path is None:
            candidates = [
                os.path.join(self.dict_dir, "command_schema.json"),
                os.path.join(os.path.dirname(os.path.dirname(self.base_dir)), "schemas", "command_schema.json"),
                os.path.join(self.base_dir, "schemas", "command_schema.json"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    schema_path = c
                    break

        if not schema_path or not os.path.exists(schema_path):
            raise FileNotFoundError(f"Command schema file not found in candidates: {schema_path}")

        self.schema_path = schema_path
        with open(self.schema_path, "r", encoding="utf-8") as f:
            self.schema = json.load(f)

        # 3. Resolve Backend & Model Directory
        resolved_backend, resolved_model_dir = self._resolve_backend_and_model(
            self.requested_backend, model_dir
        )
        self.backend: str = resolved_backend
        self.model_dir: str = resolved_model_dir

        # 4. Load Engine (lazy imports keep ONNX runtime strictly PyTorch-free!)
        self.engine = None
        self.model = None
        self.mahalanobis = None

        t0 = time.perf_counter()
        if self.backend in ("onnx_int8", "onnx_fp32"):
            try:
                from nlu.onnx_engine import OnnxSetFitEngine
            except ImportError:
                try:
                    from src.nlu.onnx_engine import OnnxSetFitEngine
                except ImportError:
                    from .onnx_engine import OnnxSetFitEngine

            onnx_file = "model_int8.onnx" if self.backend == "onnx_int8" else "model_fp32.onnx"
            if not os.path.exists(os.path.join(self.model_dir, onnx_file)):
                onnx_file = None

            self.engine = OnnxSetFitEngine(
                model_dir=self.model_dir,
                onnx_filename=onnx_file,
                num_threads=self.num_threads,
                load_mahalanobis=self.enable_mahalanobis,
            )
            self.labels: List[str] = list(self.engine.labels)
            self.mahalanobis = self.engine.mahalanobis
        else:
            import torch
            from setfit import SetFitModel

            if hasattr(torch, "set_num_threads") and self.num_threads > 0:
                torch.set_num_threads(self.num_threads)

            self.model = SetFitModel.from_pretrained(self.model_dir, local_files_only=True)
            if hasattr(self.model, "to"):
                try:
                    self.model.to("cpu")
                except Exception:
                    pass
            self.labels = self._resolve_labels()

            maha_path = os.path.join(self.model_dir, "mahalanobis_ood.npz")
            if self.enable_mahalanobis and os.path.exists(maha_path):
                try:
                    from nlu.mahalanobis_ood import MahalanobisOODDetector
                except ImportError:
                    try:
                        from src.nlu.mahalanobis_ood import MahalanobisOODDetector
                    except ImportError:
                        from .mahalanobis_ood import MahalanobisOODDetector
                self.mahalanobis = MahalanobisOODDetector.load(maha_path)

        self.load_duration_s = time.perf_counter() - t0

        # 5. Warm up execution caches
        self.command_counter = 0
        self._warmup()

    def _model_search_roots(self) -> List[str]:
        base = Path(self.base_dir).resolve()
        roots = [
            base / "models",
            Path("/home/admin/Downloads"),
            base.parent / "models",
            base.parent.parent / "models",
            base.parent.parent.parent / "NLP" / "models",
        ]
        return [str(r) for r in roots]

    def _resolve_backend_and_model(
        self, backend: str, user_path: Optional[str]
    ) -> Tuple[str, str]:
        """Select backend and model directory with graceful auto-discovery."""
        if backend not in ("auto", "onnx_int8", "onnx_fp32", "pytorch"):
            raise ValueError(
                f"Unsupported backend={backend!r}; expected 'auto', 'onnx_int8', 'onnx_fp32', or 'pytorch'."
            )

        if user_path and os.path.exists(user_path):
            abs_path = os.path.abspath(user_path)
            if backend == "auto":
                if os.path.exists(os.path.join(abs_path, "model_int8.onnx")):
                    return "onnx_int8", abs_path
                if os.path.exists(os.path.join(abs_path, "model_fp32.onnx")):
                    return "onnx_fp32", abs_path
                return "pytorch", abs_path
            return backend, abs_path

        roots = self._model_search_roots()
        candidates_by_backend = {
            "onnx_int8": [
                (os.path.join(r, "setfit_bge-micro-v2_8k_onnx_int8"), "model_int8.onnx")
                for r in roots
            ],
            "onnx_fp32": [
                (os.path.join(r, "setfit_bge-micro-v2_8k_onnx_fp32"), "model_fp32.onnx")
                for r in roots
            ],
            "pytorch": [
                (os.path.join(r, "setfit_bge-micro-v2_8k"), "model.safetensors")
                for r in roots
            ],
        }

        order = ["onnx_int8", "onnx_fp32", "pytorch"] if backend == "auto" else [backend]
        checked: List[str] = []
        for b in order:
            for dpath, sentinel in candidates_by_backend[b]:
                checked.append(f"{b}: {dpath}")
                if os.path.exists(os.path.join(dpath, sentinel)):
                    return b, os.path.abspath(dpath)

        raise FileNotFoundError(
            "SetFit/ONNX model bundle not found. Checked:\n"
            + "\n".join(f" - {c}" for c in checked)
            + "\nPlease provide the path using --model-dir."
        )

    def _resolve_labels(self) -> List[str]:
        """Resolve ordered list of intent labels from PyTorch SetFit model head or configs."""
        if hasattr(self.model, "model_head") and hasattr(self.model.model_head, "classes_"):
            classes = self.model.model_head.classes_
            if classes is not None and len(classes) > 0:
                return [str(c) for c in classes]

        if hasattr(self.model, "labels") and self.model.labels:
            return [str(c) for c in self.model.labels]

        cfg_path = os.path.join(self.model_dir, "config_setfit.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    if "labels" in cfg and isinstance(cfg["labels"], list):
                        return [str(c) for c in cfg["labels"]]
            except Exception:
                pass

        raise RuntimeError("Unable to determine label list from SetFit model.")

    def _warmup(self) -> None:
        """Run two warmup inferences so CPU kernels and allocator pools are hot."""
        try:
            if self.engine is not None:
                self.engine.predict_single("warmup inference", use_mahalanobis=self.enable_mahalanobis)
                self.engine.predict_single("system ready", use_mahalanobis=self.enable_mahalanobis)
            elif self.model is not None:
                self.model.predict_proba(["warmup inference"])
                self.model.predict_proba(["system ready"])
        except Exception:
            pass

    def _classify_and_score(
        self, normalized_text: str
    ) -> Tuple[str, float, Optional[Dict[str, Any]]]:
        """Single-pass intent classification + optional Mahalanobis OOD distance."""
        if self.engine is not None:
            out = self.engine.predict_single(
                normalized_text,
                use_mahalanobis=self.enable_mahalanobis,
                mahalanobis_threshold=self.mahalanobis_threshold,
            )
            return out["intent"], float(out["confidence"]), out["mahalanobis"]

        # Legacy PyTorch fallback
        emb = np.asarray(
            self.model.model_body.encode([normalized_text], show_progress_bar=False)[0],
            dtype=np.float32,
        )
        probs = np.asarray(self.model.model_head.predict_proba(emb[None, :])[0], dtype=np.float32)
        best_idx = int(np.argmax(probs))
        predicted_intent = self.labels[best_idx]
        confidence = float(probs[best_idx])

        maha_res: Optional[Dict[str, Any]] = None
        if self.enable_mahalanobis and self.mahalanobis is not None:
            maha_res = self.mahalanobis.score(emb, threshold=self.mahalanobis_threshold)
        return predicted_intent, confidence, maha_res

    def process(self, raw_transcript: str) -> Dict[str, Any]:
        """Execute full end-to-end voice-to-intent edge pipeline in a single pass.

        Args:
            raw_transcript: Spoken utterance text from ASR.

        Returns:
            Validated 10-key dictionary payload conforming to schemas/command_schema.json.
        """
        t0 = time.perf_counter()
        epoch_time = time.time()
        self.command_counter += 1

        # Stage 1: Lexical Normalization
        _, normalized_text = self.normalizer.process(raw_transcript)

        # Stage 2a: Single-Pass Intent Classification & Stage 2b: Mahalanobis OOD Score
        predicted_intent, confidence, maha_res = self._classify_and_score(normalized_text)
        confidence = max(0.0, min(confidence, 1.0))

        # Safety-critical emergency commands are never blocked by OOD gating
        is_emergency = check_emergency_override(raw_transcript) is not None
        maha_ood = bool(maha_res["is_ood"]) if (maha_res is not None and not is_emergency) else False

        # Map model label to schema intent, apply Mahalanobis rejection & safety overrides
        canonical_intent, confidence = apply_safety_and_canonical_rules(
            raw_text=raw_transcript,
            predicted_label=predicted_intent,
            confidence=confidence,
            mahalanobis_rejected=maha_ood,
        )

        # Stage 3: Slot Extraction & Safety Gatekeeper
        extracted_slots = self.slot_extractor.extract(canonical_intent, normalized_text)
        final_intent, final_cat, final_prio, sanitized_slots, status = (
            self.slot_extractor.validate_command(
                predicted_intent=canonical_intent,
                slots=extracted_slots,
                raw_text=raw_transcript,
                confidence=confidence,
            )
        )

        # Confidence Threshold Check for EXECUTE status
        if status == "EXECUTE" and confidence < self.softmax_threshold:
            status = "AMBIGUOUS"

        # Emergency Enforcement
        if final_intent in ("clear_emergency", "halt_emergency"):
            final_prio = "HIGH"
            final_cat = "EMERGENCY"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Record side-channel diagnostics without altering the strict 10-key schema envelope
        self.last_diagnostics = {
            "backend": self.backend,
            "raw_predicted_intent": predicted_intent,
            "softmax_confidence": round(confidence, 4),
            "mahalanobis_enabled": bool(self.enable_mahalanobis and self.mahalanobis is not None),
            "mahalanobis_distance": round(float(maha_res["min_distance"]), 4) if maha_res else None,
            "mahalanobis_threshold": round(float(maha_res["threshold"]), 4) if maha_res else None,
            "mahalanobis_ood": bool(maha_res["is_ood"]) if maha_res else False,
            "mahalanobis_rejected": bool(maha_ood),
            "nearest_id_intent": maha_res["nearest_id_intent"] if maha_res else None,
        }

        # Stage 4: Top-Level Production Envelope (10 Mandatory Keys)
        now_dt = datetime.fromtimestamp(epoch_time)
        command_id = f"cmd_{now_dt.strftime('%m%d_%H%M%S')}_{self.command_counter:03d}"

        payload: Dict[str, Any] = {
            "command_id": command_id,
            "timestamp": round(epoch_time, 3),
            "latency_ms": latency_ms,
            "raw_transcript": raw_transcript,
            "intent": final_intent,
            "category": final_cat,
            "slots": sanitized_slots,
            "confidence": round(confidence, 2),
            "priority": final_prio,
            "status": status,
        }

        # Stage 5: Strict JSON Schema Validation (Draft 2020-12)
        jsonschema.validate(instance=payload, schema=self.schema)

        return payload
