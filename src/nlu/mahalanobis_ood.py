"""Embedding-space Out-of-Domain (OOD) detection via Mahalanobis Distance.

Zero PyTorch and zero scikit-learn dependencies at inference time: only NumPy
is required for loading saved statistics, computing distances, and scoring.
``sklearn.covariance.LedoitWolf`` is imported lazily only inside ``fit()``.

References:
  - Lee et al. (NeurIPS 2018), A Simple Unified Framework for Detecting
    Out-of-Distribution Samples and Adversarial Attacks.
  - Podolskiy et al. (AAAI 2021), Revisiting Mahalanobis Distance for
    Transformer-Based Out-of-Domain Detection.
  - Ledoit & Wolf (JMVA 2004), A Well-Conditioned Estimator for
    Large-Dimensional Covariance Matrices.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


class MahalanobisOODDetector:
    """Class-conditional Mahalanobis distance OOD detector with tied covariance.

    Stores:
      - ``id_labels``: ordered list of in-domain class labels (excludes ``unknown``)
      - ``centroids``: float32 array of shape ``(C, D)``
      - ``precision``: float32 regularized inverse covariance matrix ``(D, D)``
      - ``threshold``: float scalar rejection threshold (reject if ``min_d > threshold``)
    """

    def __init__(
        self,
        id_labels: Sequence[str],
        centroids: np.ndarray,
        precision: np.ndarray,
        threshold: float = float("inf"),
        l2_normalize: bool = False,
        shrinkage: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.id_labels: List[str] = [str(lbl) for lbl in id_labels]
        self.centroids: np.ndarray = np.asarray(centroids, dtype=np.float32)
        self.precision: np.ndarray = np.asarray(precision, dtype=np.float32)
        self.threshold: float = float(threshold)
        self.l2_normalize: bool = bool(l2_normalize)
        self.shrinkage: float = float(shrinkage)
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}

        if self.centroids.ndim != 2:
            raise ValueError(f"Expected 2D centroids (C, D), got {self.centroids.shape}")
        if self.precision.shape != (self.centroids.shape[1], self.centroids.shape[1]):
            raise ValueError(
                f"Precision shape {self.precision.shape} does not match dim {self.centroids.shape[1]}"
            )
        if len(self.id_labels) != self.centroids.shape[0]:
            raise ValueError(
                f"Label count {len(self.id_labels)} does not match centroids {self.centroids.shape[0]}"
            )

    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        labels: Sequence[str],
        exclude_labels: Iterable[str] = ("unknown",),
        l2_normalize: bool = False,
        reg_method: str = "ledoit_wolf",
        ridge_alpha: float = 1e-2,
    ) -> "MahalanobisOODDetector":
        """Fit class centroids and tied regularized precision matrix on ID data."""
        emb = np.asarray(embeddings, dtype=np.float64)
        if emb.ndim != 2:
            raise ValueError(f"Expected 2D embeddings (N, D), got {emb.shape}")
        if len(labels) != emb.shape[0]:
            raise ValueError(f"Labels length {len(labels)} != embeddings rows {emb.shape[0]}")

        excluded = {str(e) for e in exclude_labels}
        mask = np.array([str(y) not in excluded for y in labels], dtype=bool)
        if not np.any(mask):
            raise ValueError("No in-domain samples remain after excluding OOD labels.")

        emb_id = emb[mask]
        labels_id = [str(y) for y, keep in zip(labels, mask) if keep]

        if l2_normalize:
            emb_id = _l2_normalize_rows(emb_id)

        id_classes = sorted(set(labels_id))
        dim = emb_id.shape[1]
        centroids = np.zeros((len(id_classes), dim), dtype=np.float64)
        residuals = np.empty_like(emb_id, dtype=np.float64)

        class_counts: Dict[str, int] = {}
        labels_arr = np.asarray(labels_id)
        for ci, cname in enumerate(id_classes):
            cmask = labels_arr == cname
            class_counts[cname] = int(np.sum(cmask))
            mu_c = np.mean(emb_id[cmask], axis=0)
            centroids[ci] = mu_c
            residuals[cmask] = emb_id[cmask] - mu_c

        if reg_method == "ledoit_wolf":
            from sklearn.covariance import LedoitWolf

            lw = LedoitWolf(assume_centered=True).fit(residuals)
            cov = lw.covariance_
            shrinkage = float(lw.shrinkage_)
            try:
                precision = lw.precision_
                if not np.all(np.isfinite(precision)):
                    raise ValueError("Non-finite precision from LedoitWolf")
            except Exception:
                precision = np.linalg.pinv(cov, hermitian=True)
        elif reg_method == "ridge":
            n_id = residuals.shape[0]
            emp_cov = (residuals.T @ residuals) / max(n_id, 1)
            avg_var = float(np.trace(emp_cov)) / dim
            cov = (1.0 - ridge_alpha) * emp_cov + (ridge_alpha * max(avg_var, 1e-12)) * np.eye(dim)
            shrinkage = float(ridge_alpha)
            try:
                precision = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                precision = np.linalg.pinv(cov, hermitian=True)
        else:
            raise ValueError(f"Unsupported reg_method={reg_method!r}; expected 'ledoit_wolf' or 'ridge'.")

        # Symmetrize for numerical stability
        precision = 0.5 * (precision + precision.T)

        eigvals = np.linalg.eigvalsh(cov)
        cond_num = float(np.max(eigvals) / max(np.min(eigvals), 1e-18))

        metadata: Dict[str, Any] = {
            "reg_method": reg_method,
            "ridge_alpha": float(ridge_alpha) if reg_method == "ridge" else None,
            "shrinkage": shrinkage,
            "l2_normalize": bool(l2_normalize),
            "n_fit_samples": int(emb_id.shape[0]),
            "n_id_classes": int(len(id_classes)),
            "embedding_dim": int(dim),
            "exclude_labels": sorted(excluded),
            "class_counts": class_counts,
            "cov_min_eig": float(np.min(eigvals)),
            "cov_max_eig": float(np.max(eigvals)),
            "cov_condition_number": cond_num,
        }

        return cls(
            id_labels=id_classes,
            centroids=centroids.astype(np.float32),
            precision=precision.astype(np.float32),
            threshold=float("inf"),
            l2_normalize=l2_normalize,
            shrinkage=shrinkage,
            metadata=metadata,
        )

    def distances(self, embedding: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance from embedding(s) to every ID class centroid.

        Args:
            embedding: Array of shape ``(D,)`` or ``(N, D)``.

        Returns:
            Float32 array of shape ``(C,)`` for 1D input or ``(N, C)`` for 2D input.
        """
        arr = np.asarray(embedding, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.centroids.shape[1]:
            raise ValueError(
                f"Expected embedding shape (*, {self.centroids.shape[1]}), got {arr.shape}"
            )

        if self.l2_normalize:
            arr = _l2_normalize_rows(arr)

        # Compute via float32/float64 matmul: for (N, C, D) use float64 when batched moderately
        # Single-query path is tiny: (12, 384) @ (384, 384)
        diff = arr[:, None, :] - self.centroids[None, :, :]  # (N, C, D)
        if arr.shape[0] <= 256:
            # Fast BLAS-friendly contraction: (N, C, D) @ (D, D) -> (N, C, D)
            proj = diff @ self.precision
            d_sq = np.sum(proj * diff, axis=-1)
        else:
            # Chunked to avoid large temporary allocations on big eval sets
            d_sq = np.empty((arr.shape[0], self.centroids.shape[0]), dtype=np.float32)
            step = 256
            for start in range(0, arr.shape[0], step):
                end = min(start + step, arr.shape[0])
                chunk = diff[start:end]
                proj = chunk @ self.precision
                d_sq[start:end] = np.sum(proj * chunk, axis=-1)

        dists = np.sqrt(np.maximum(d_sq, 0.0)).astype(np.float32)
        return dists[0] if single else dists

    def min_distances(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(min_distances, nearest_class_indices)`` for batch or single input."""
        d = self.distances(embeddings)
        if d.ndim == 1:
            idx = int(np.argmin(d))
            return np.float32(d[idx]), np.int64(idx)
        idx = np.argmin(d, axis=1)
        mins = d[np.arange(d.shape[0]), idx]
        return mins, idx

    def calibrate_threshold(
        self,
        val_embeddings: np.ndarray,
        val_labels: Sequence[str],
        exclude_labels: Iterable[str] = ("unknown",),
        quantile: float = 0.995,
        scale: float = 1.0,
    ) -> Dict[str, float]:
        """Unsupervised threshold calibration using only in-domain validation samples."""
        if not (0.0 < quantile <= 1.0):
            raise ValueError(f"quantile must be in (0, 1], got {quantile}")
        excluded = {str(e) for e in exclude_labels}
        mask = np.array([str(y) not in excluded for y in val_labels], dtype=bool)
        if not np.any(mask):
            raise ValueError("No in-domain validation samples available for calibration.")

        emb_id = np.asarray(val_embeddings, dtype=np.float32)[mask]
        min_d, _ = self.min_distances(emb_id)
        min_d = np.asarray(min_d, dtype=np.float64)

        self.threshold = float(np.quantile(min_d, quantile) * scale)
        stats: Dict[str, float] = {
            "val_id_count": int(min_d.shape[0]),
            "val_id_mean": float(np.mean(min_d)),
            "val_id_std": float(np.std(min_d)),
            "val_id_p50": float(np.percentile(min_d, 50)),
            "val_id_p95": float(np.percentile(min_d, 95)),
            "val_id_p99": float(np.percentile(min_d, 99)),
            "val_id_p995": float(np.percentile(min_d, 99.5)),
            "val_id_max": float(np.max(min_d)),
            "calibration_quantile": float(quantile),
            "calibration_scale": float(scale),
            "threshold": float(self.threshold),
            "val_id_retention_at_threshold": float(np.mean(min_d <= self.threshold)),
        }
        self.metadata["calibration"] = stats
        return stats

    def score(
        self,
        embedding: np.ndarray,
        threshold: Optional[float] = None,
        include_class_distances: bool = False,
    ) -> Dict[str, Any]:
        """Score a single embedding vector against all ID centroids."""
        d = self.distances(embedding)
        if d.ndim != 1:
            raise ValueError("score() expects a single 1D embedding vector.")
        best_idx = int(np.argmin(d))
        min_dist = float(d[best_idx])
        thr = float(self.threshold if threshold is None else threshold)

        out: Dict[str, Any] = {
            "min_distance": min_dist,
            "nearest_id_intent": self.id_labels[best_idx],
            "threshold": thr,
            "is_ood": bool(min_dist > thr),
        }
        if include_class_distances:
            out["class_distances"] = {
                lbl: float(d[i]) for i, lbl in enumerate(self.id_labels)
            }
        return out

    def save(self, path: str) -> None:
        """Save detector state as a pickle-free NumPy ``.npz`` archive."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez(
            path,
            id_labels=np.asarray(self.id_labels, dtype=np.str_),
            centroids=self.centroids.astype(np.float32),
            precision=self.precision.astype(np.float32),
            threshold=np.asarray([self.threshold], dtype=np.float64),
            l2_normalize=np.asarray([self.l2_normalize], dtype=np.bool_),
            shrinkage=np.asarray([self.shrinkage], dtype=np.float64),
            metadata_json=np.asarray([json.dumps(self.metadata)], dtype=np.str_),
        )

    @classmethod
    def load(cls, path: str) -> "MahalanobisOODDetector":
        """Load detector state from a ``.npz`` archive without pickle or sklearn."""
        with np.load(path, allow_pickle=False) as data:
            id_labels = [str(x) for x in data["id_labels"].tolist()]
            centroids = data["centroids"].astype(np.float32)
            precision = data["precision"].astype(np.float32)
            threshold = float(data["threshold"][0])
            l2_normalize = bool(data["l2_normalize"][0])
            shrinkage = float(data["shrinkage"][0])
            metadata = {}
            if "metadata_json" in data:
                metadata = json.loads(str(data["metadata_json"][0]))
        return cls(
            id_labels=id_labels,
            centroids=centroids,
            precision=precision,
            threshold=threshold,
            l2_normalize=l2_normalize,
            shrinkage=shrinkage,
            metadata=metadata,
        )
