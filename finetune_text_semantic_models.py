import argparse
import csv
import gc
import json
import math
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = Path(__file__).resolve().parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from benchmark_semantic_models import (  # noqa: E402
    DEFAULT_AUDIO_ROOT,
    DEFAULT_DATA_JSON,
    DEFAULT_MODEL_PATHS,
    ModelSpec,
    build_model_specs,
    check_safetensors_headers,
    cleanup_torch,
    load_entries,
    load_model_paths,
    needs_trust_remote_code,
    torch_dtype_from_arg,
)


DEFAULT_RESULTS_DIR = ROOT / "benchmarks" / "results" / "text_finetune"
DEFAULT_EXTRA_TRANSCRIPTS = Path("../recognition_savedata/dataset/all_transcript.json")


@dataclass
class ProjectorPack:
    state_dict: Dict[str, torch.Tensor]
    input_dim: int
    target_dim: int
    dropout: float
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    best_epoch: int
    best_val_loss: float


class ProjectionRegressor(nn.Module):
    def __init__(self, input_dim: int, target_dim: int = 768, dropout: float = 0.10) -> None:
        super().__init__()
        self.project = nn.Linear(input_dim, target_dim)
        self.norm = nn.LayerNorm(target_dim)
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(target_dim, 1)

        if input_dim == target_dim:
            with torch.no_grad():
                self.project.weight.copy_(torch.eye(target_dim))
                self.project.bias.zero_()

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.project(x)
        z = self.norm(z)
        z = F.gelu(z)
        return F.normalize(z, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.embed(x)
        return self.regressor(self.dropout(z)).squeeze(-1)


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return value


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def slug(text: str) -> str:
    keep = []
    for ch in text.lower():
        if ch.isalnum():
            keep.append(ch)
        elif keep and keep[-1] != "_":
            keep.append("_")
    return "".join(keep).strip("_") or "model"


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    denom = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(denom, eps)


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    if np.std(y_true) <= 1e-12 or np.std(y_pred) <= 1e-12:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "pearson": pearson,
    }


def round_metric(value: Any, digits: int = 4) -> Any:
    try:
        v = float(value)
    except Exception:
        return value
    if not math.isfinite(v):
        return ""
    return round(v, digits)


def cross_val_ridge_predictions(X: np.ndarray, y: np.ndarray, folds: int, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    n = len(y)
    n_splits = min(max(2, folds), n)
    preds = np.zeros(n, dtype=np.float64)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in kf.split(X):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx] = model.predict(X[test_idx])
    return preds, metric_dict(y, preds)


def read_jsonl(path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if limit and len(rows) >= limit:
                break
    return rows


def extra_text_from_row(row: Dict[str, Any]) -> str:
    pieces: List[str] = []
    sentence = str(row.get("sentence", "") or "").strip()
    if sentence:
        pieces.append(sentence)
    for item in row.get("sentences", []) or []:
        if isinstance(item, dict):
            text = str(item.get("text", "") or "").strip()
            if text and text not in pieces:
                pieces.append(text)
    return " ".join(pieces).strip()


def load_extra_transcripts(path: Path, limit: int = 0) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for i, row in enumerate(read_jsonl(path, limit=limit)):
        text = extra_text_from_row(row)
        if not text:
            continue
        audio = row.get("audio", {})
        audio_path = audio.get("path", "") if isinstance(audio, dict) else ""
        items.append({"extra_id": str(i), "audio_path": str(audio_path), "text": text})
    return items


def invalid_embedding_reason(X: np.ndarray) -> Optional[str]:
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        return f"bad embedding shape={X.shape}"
    finite_ratio = float(np.isfinite(X).mean())
    if finite_ratio < 1.0:
        return f"non-finite values, finite_ratio={finite_ratio:.4f}"
    norms = np.linalg.norm(X, axis=1)
    zero_count = int((norms <= 1e-8).sum())
    if zero_count:
        return f"{zero_count}/{len(norms)} all-zero rows"
    return None


def encode_with_sentence_transformer(
    spec: ModelSpec,
    texts: Sequence[str],
    batch_size: int,
    device: str,
    dtype: str,
    max_length: Optional[int],
    show_progress: bool,
) -> Tuple[np.ndarray, int]:
    from sentence_transformers import SentenceTransformer

    kwargs: Dict[str, Any] = {"local_files_only": True}
    if needs_trust_remote_code(spec.path):
        kwargs["trust_remote_code"] = True
    model_kwargs: Dict[str, Any] = {}
    torch_dtype = torch_dtype_from_arg(dtype, device)
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs

    try:
        model = SentenceTransformer(str(spec.path), device=device, **kwargs)
    except TypeError:
        kwargs.pop("model_kwargs", None)
        model = SentenceTransformer(str(spec.path), device=device, **kwargs)

    if max_length:
        try:
            model.max_seq_length = int(max_length)
        except Exception:
            pass

    dim = model.get_sentence_embedding_dimension() or spec.dim_hint or 0
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )
    del model
    cleanup_torch()
    return l2_normalize(np.asarray(vectors, dtype=np.float32)), int(dim)


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
    batch = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[batch, lengths]


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.device).float()
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (hidden * mask).sum(dim=1) / denom


def encode_with_auto_model(
    spec: ModelSpec,
    texts: Sequence[str],
    batch_size: int,
    device: str,
    dtype: str,
    max_length: int,
    pooling: str,
) -> Tuple[np.ndarray, int]:
    from transformers import AutoModel, AutoTokenizer

    trust_remote_code = needs_trust_remote_code(spec.path)
    tokenizer = AutoTokenizer.from_pretrained(
        str(spec.path),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": trust_remote_code,
    }
    torch_dtype = torch_dtype_from_arg(dtype, device)
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    model = AutoModel.from_pretrained(str(spec.path), **model_kwargs).to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    all_vectors: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            try:
                outputs = model(**inputs, return_dict=True, use_cache=False)
            except TypeError:
                outputs = model(**inputs, return_dict=True)
            hidden = outputs.last_hidden_state
            mask = inputs.get("attention_mask")
            if mask is None:
                pooled = hidden.mean(dim=1)
            elif pooling == "cls":
                pooled = hidden[:, 0]
            elif pooling == "last":
                pooled = last_token_pool(hidden, mask)
            elif pooling == "mean":
                pooled = mean_pool(hidden, mask)
            else:
                model_type = str(getattr(model.config, "model_type", "")).lower()
                if any(name in model_type for name in ["qwen", "llama", "mistral", "gemma"]):
                    pooled = last_token_pool(hidden, mask)
                else:
                    pooled = mean_pool(hidden, mask)
            pooled = F.normalize(pooled.float(), p=2, dim=1)
            all_vectors.append(pooled.detach().cpu().numpy().astype(np.float32))

    dim = int(all_vectors[0].shape[1]) if all_vectors else int(spec.dim_hint or 0)
    del model
    cleanup_torch()
    return l2_normalize(np.concatenate(all_vectors, axis=0)), dim


def encode_texts(
    spec: ModelSpec,
    texts: Sequence[str],
    args: argparse.Namespace,
    device: str,
) -> Tuple[np.ndarray, int, str, str]:
    first_error = ""
    try:
        X, dim = encode_with_sentence_transformer(
            spec=spec,
            texts=texts,
            batch_size=args.text_batch_size,
            device=device,
            dtype=args.dtype,
            max_length=args.max_length,
            show_progress=args.show_progress,
        )
        reason = invalid_embedding_reason(X)
        if reason:
            raise RuntimeError(f"SentenceTransformer produced invalid embeddings: {reason}")
        return X, dim, "sentence-transformers", ""
    except Exception as e:
        first_error = f"{type(e).__name__}: {e}"
        cleanup_torch()
        if not args.fallback_auto_model:
            raise

    try:
        X, dim = encode_with_auto_model(
            spec=spec,
            texts=texts,
            batch_size=args.text_batch_size,
            device=device,
            dtype=args.dtype,
            max_length=args.max_length,
            pooling=args.fallback_pooling,
        )
        reason = invalid_embedding_reason(X)
        if reason:
            raise RuntimeError(f"AutoModel produced invalid embeddings: {reason}")
        note = f"SentenceTransformer path failed; used AutoModel fallback. First error: {first_error}"
        return X, dim, "transformers-auto-model", note
    except Exception as e:
        cleanup_torch()
        raise RuntimeError(
            f"SentenceTransformer failed ({first_error}); AutoModel fallback failed ({type(e).__name__}: {e})"
        ) from e


def make_scaled_arrays(X: np.ndarray, y: np.ndarray, seed: int, val_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(y)
    if n < 10 or val_fraction <= 0:
        idx = rng.permutation(n)
        return idx, np.array([], dtype=np.int64)
    val_count = max(1, int(round(n * val_fraction)))
    val_count = min(val_count, n - 2)
    perm = rng.permutation(n)
    return perm[val_count:], perm[:val_count]


def train_projector(X: np.ndarray, y: np.ndarray, args: argparse.Namespace, seed: int) -> ProjectorPack:
    set_seed(seed)
    train_idx, val_idx = make_scaled_arrays(X, y, seed, args.val_fraction)
    if len(train_idx) == 0:
        train_idx = np.arange(len(y))
        val_idx = np.array([], dtype=np.int64)

    x_mean = X[train_idx].mean(axis=0, keepdims=True).astype(np.float32)
    x_std = X[train_idx].std(axis=0, keepdims=True).astype(np.float32)
    x_std = np.maximum(x_std, 1e-6)
    y_mean = float(y[train_idx].mean())
    y_std = float(y[train_idx].std())
    if y_std <= 1e-6:
        y_std = 1.0

    Xs = ((X.astype(np.float32) - x_mean) / x_std).astype(np.float32)
    ys = ((y.astype(np.float32) - y_mean) / y_std).astype(np.float32)

    head_device = select_device(args.head_device)
    model = ProjectionRegressor(
        input_dim=X.shape[1],
        target_dim=args.target_dim,
        dropout=args.dropout,
    ).to(head_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    x_tensor = torch.from_numpy(Xs).to(head_device)
    y_tensor = torch.from_numpy(ys).to(head_device)
    train_tensor_idx = torch.as_tensor(train_idx, dtype=torch.long, device=head_device)
    val_tensor_idx = torch.as_tensor(val_idx, dtype=torch.long, device=head_device)

    best_state = deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    batch_size = min(args.head_batch_size, len(train_idx))

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_tensor_idx[torch.randperm(len(train_tensor_idx), device=head_device)]
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            pred = model(x_tensor[idx])
            loss = F.smooth_l1_loss(pred, y_tensor[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_idx = val_tensor_idx if len(val_tensor_idx) else train_tensor_idx
            val_pred = model(x_tensor[eval_idx])
            val_loss = F.smooth_l1_loss(val_pred, y_tensor[eval_idx]).item()

        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    del model, optimizer, x_tensor, y_tensor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ProjectorPack(
        state_dict={k: v.detach().cpu() for k, v in best_state.items()},
        input_dim=X.shape[1],
        target_dim=args.target_dim,
        dropout=args.dropout,
        x_mean=x_mean.squeeze(0),
        x_std=x_std.squeeze(0),
        y_mean=y_mean,
        y_std=y_std,
        best_epoch=best_epoch,
        best_val_loss=best_val,
    )


def build_model_from_pack(pack: ProjectorPack, device: str) -> ProjectionRegressor:
    model = ProjectionRegressor(
        input_dim=pack.input_dim,
        target_dim=pack.target_dim,
        dropout=pack.dropout,
    ).to(device)
    model.load_state_dict(pack.state_dict)
    model.eval()
    return model


def project_and_predict(pack: ProjectorPack, X: np.ndarray, device: str) -> Tuple[np.ndarray, np.ndarray]:
    Xs = ((X.astype(np.float32) - pack.x_mean.reshape(1, -1)) / pack.x_std.reshape(1, -1)).astype(np.float32)
    model = build_model_from_pack(pack, device)
    preds: List[np.ndarray] = []
    embeds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(Xs), 256):
            xb = torch.from_numpy(Xs[start : start + 256]).to(device)
            pred = model(xb).detach().cpu().numpy().astype(np.float32)
            emb = model.embed(xb).detach().cpu().numpy().astype(np.float32)
            preds.append(pred)
            embeds.append(emb)
    del model
    pred_arr = np.concatenate(preds, axis=0) * pack.y_std + pack.y_mean
    emb_arr = l2_normalize(np.concatenate(embeds, axis=0))
    return pred_arr.astype(np.float64), emb_arr.astype(np.float32)


def cross_validate_projector(
    X: np.ndarray,
    y: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, Dict[str, float], List[Dict[str, Any]]]:
    n = len(y)
    n_splits = min(max(2, args.folds), n)
    preds = np.zeros(n, dtype=np.float64)
    fold_rows: List[Dict[str, Any]] = []
    head_device = select_device(args.head_device)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    for fold, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        pack = train_projector(X[train_idx], y[train_idx], args, seed=args.seed + fold * 1009)
        fold_pred, _ = project_and_predict(pack, X[test_idx], head_device)
        preds[test_idx] = fold_pred
        fold_metrics = metric_dict(y[test_idx], fold_pred)
        fold_rows.append(
            {
                "fold": fold,
                "train_n": len(train_idx),
                "test_n": len(test_idx),
                "best_epoch": pack.best_epoch,
                "best_val_loss": pack.best_val_loss,
                **fold_metrics,
            }
        )
    return preds, metric_dict(y, preds), fold_rows


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def save_embedding_outputs(
    model_dir: Path,
    embeddings: np.ndarray,
    entries: Sequence[Dict[str, Any]],
    model_key: str,
    raw_dim: int,
    target_dim: int,
) -> Tuple[Path, Path]:
    if embeddings.shape[1] != target_dim:
        raise ValueError(f"Expected {target_dim}-d embeddings, got shape={embeddings.shape}")
    npy_path = model_dir / "embeddings_768.npy"
    npz_path = model_dir / "embeddings_768.npz"
    index_path = model_dir / "embedding_index.csv"
    np.save(npy_path, embeddings.astype(np.float32))
    np.savez_compressed(
        npz_path,
        embeddings=embeddings.astype(np.float32),
        person=np.array([str(e.get("person", "")) for e in entries], dtype=object),
        group=np.array([str(e.get("group", "")) for e in entries], dtype=object),
        orig_id=np.array([str(e.get("orig_id", "")) for e in entries], dtype=object),
        scores=np.array([float(e.get("_score", e.get("scores", np.nan))) for e in entries], dtype=np.float32),
        text=np.array([str(e.get("_text", "")) for e in entries], dtype=object),
        model_key=np.array(model_key, dtype=object),
        raw_dim=np.array(raw_dim, dtype=np.int32),
        target_dim=np.array(target_dim, dtype=np.int32),
    )
    rows = [
        {
            "row_index": i,
            "person": e.get("person", ""),
            "group": e.get("group", ""),
            "orig_id": e.get("orig_id", ""),
            "score": e.get("_score", e.get("scores", "")),
            "text": e.get("_text", ""),
        }
        for i, e in enumerate(entries)
    ]
    write_csv(index_path, rows, ["row_index", "person", "group", "orig_id", "score", "text"])
    return npy_path, npz_path


def save_extra_embedding_outputs(
    model_dir: Path,
    embeddings: np.ndarray,
    extra_items: Sequence[Dict[str, str]],
) -> Optional[Path]:
    if len(extra_items) == 0:
        return None
    path = model_dir / "extra_transcript_embeddings_768.npz"
    np.savez_compressed(
        path,
        embeddings=embeddings.astype(np.float32),
        extra_id=np.array([item["extra_id"] for item in extra_items], dtype=object),
        audio_path=np.array([item["audio_path"] for item in extra_items], dtype=object),
        text=np.array([item["text"] for item in extra_items], dtype=object),
    )
    return path


def save_checkpoint(path: Path, pack: ProjectorPack, meta: Dict[str, Any]) -> None:
    payload = {
        "state_dict": pack.state_dict,
        "input_dim": pack.input_dim,
        "target_dim": pack.target_dim,
        "dropout": pack.dropout,
        "x_mean": pack.x_mean,
        "x_std": pack.x_std,
        "y_mean": pack.y_mean,
        "y_std": pack.y_std,
        "best_epoch": pack.best_epoch,
        "best_val_loss": pack.best_val_loss,
        "meta": meta,
    }
    torch.save(payload, path)


def model_skip_reason(spec: ModelSpec, args: argparse.Namespace, device: str) -> Optional[str]:
    if not spec.path.exists():
        return f"model path not found: {spec.path}"
    file_issue = check_safetensors_headers(spec.path)
    if file_issue:
        return f"local model file check failed: {file_issue}"
    if spec.large and device == "cpu" and not args.allow_large_on_cpu:
        return (
            "large text model skipped on CPU; rerun with --device cuda "
            "or pass --allow-large-on-cpu for a slow stress test"
        )
    return None


def run_one_model(
    spec: ModelSpec,
    entries: Sequence[Dict[str, Any]],
    y: np.ndarray,
    extra_items: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    device: str,
    run_dir: Path,
) -> Dict[str, Any]:
    model_dir = run_dir / "models" / spec.key
    model_dir.mkdir(parents=True, exist_ok=True)
    row: Dict[str, Any] = {
        "model_key": spec.key,
        "model": spec.name,
        "status": "pending",
        "n_samples": len(entries),
        "raw_dim": spec.dim_hint or "",
        "target_dim": args.target_dim,
        "encode_backend": "",
        "encode_sec": "",
        "tune_sec": "",
        "raw_rmse": "",
        "raw_mae": "",
        "raw_r2": "",
        "raw_pearson": "",
        "tuned_rmse": "",
        "tuned_mae": "",
        "tuned_r2": "",
        "tuned_pearson": "",
        "embedding_npy": "",
        "embedding_npz": "",
        "checkpoint": "",
        "notes": spec.notes,
    }

    skip = model_skip_reason(spec, args, device)
    if skip:
        row["status"] = "skipped"
        row["notes"] = f"{spec.notes}; {skip}".strip("; ")
        return row

    texts = [str(e["_text"]) for e in entries]
    extra_texts = [item["text"] for item in extra_items] if args.encode_extra_transcripts else []
    all_texts = texts + extra_texts
    start = time.perf_counter()
    try:
        X_all, raw_dim, backend, encode_note = encode_texts(spec, all_texts, args, device)
        encode_sec = time.perf_counter() - start
        X = X_all[: len(entries)]
        X_extra = X_all[len(entries) :] if extra_texts else np.zeros((0, raw_dim), dtype=np.float32)
        row["raw_dim"] = raw_dim
        row["encode_backend"] = backend
        row["encode_sec"] = round(encode_sec, 3)
        if encode_note:
            row["notes"] = f"{row['notes']}; {encode_note}".strip("; ")

        raw_preds, raw_metrics = cross_val_ridge_predictions(X, y, args.folds, args.seed)

        tune_start = time.perf_counter()
        tuned_preds, tuned_metrics, fold_rows = cross_validate_projector(X, y, args)
        full_pack = train_projector(X, y, args, seed=args.seed + 777)
        final_preds, final_embeddings = project_and_predict(full_pack, X, select_device(args.head_device))
        tune_sec = time.perf_counter() - tune_start

        embedding_npy, embedding_npz = save_embedding_outputs(
            model_dir=model_dir,
            embeddings=final_embeddings,
            entries=entries,
            model_key=spec.key,
            raw_dim=raw_dim,
            target_dim=args.target_dim,
        )
        extra_path = None
        if len(extra_items) and args.encode_extra_transcripts:
            _, extra_embeddings = project_and_predict(full_pack, X_extra, select_device(args.head_device))
            extra_path = save_extra_embedding_outputs(model_dir, extra_embeddings, extra_items)

        checkpoint_path = model_dir / "projection_head.pt"
        save_checkpoint(
            checkpoint_path,
            full_pack,
            {
                "model_key": spec.key,
                "model_name": spec.name,
                "local_path": str(spec.path),
                "raw_dim": raw_dim,
                "target_dim": args.target_dim,
                "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "design": "frozen text encoder + supervised 768d projection/regression head",
            },
        )

        prediction_rows = []
        for i, entry in enumerate(entries):
            prediction_rows.append(
                {
                    "row_index": i,
                    "person": entry.get("person", ""),
                    "group": entry.get("group", ""),
                    "orig_id": entry.get("orig_id", ""),
                    "score": float(y[i]),
                    "raw_ridge_oof_pred": raw_preds[i],
                    "tuned_oof_pred": tuned_preds[i],
                    "final_full_model_pred": final_preds[i],
                    "tuned_abs_error": abs(float(y[i]) - float(tuned_preds[i])),
                    "text": entry.get("_text", ""),
                }
            )
        write_csv(
            model_dir / "predictions.csv",
            prediction_rows,
            [
                "row_index",
                "person",
                "group",
                "orig_id",
                "score",
                "raw_ridge_oof_pred",
                "tuned_oof_pred",
                "final_full_model_pred",
                "tuned_abs_error",
                "text",
            ],
        )
        write_csv(
            model_dir / "fold_metrics.csv",
            fold_rows,
            ["fold", "train_n", "test_n", "best_epoch", "best_val_loss", "rmse", "mae", "r2", "pearson"],
        )

        metrics = {
            "model_key": spec.key,
            "model": spec.name,
            "raw_dim": raw_dim,
            "target_dim": args.target_dim,
            "raw_ridge": raw_metrics,
            "tuned_oof": tuned_metrics,
            "full_model_fit": metric_dict(y, final_preds),
            "best_epoch_full": full_pack.best_epoch,
            "embedding_npy": str(embedding_npy),
            "embedding_npz": str(embedding_npz),
            "extra_embeddings": "" if extra_path is None else str(extra_path),
        }
        (model_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        row.update(
            {
                "status": "ok",
                "tune_sec": round(tune_sec, 3),
                "raw_rmse": round_metric(raw_metrics["rmse"]),
                "raw_mae": round_metric(raw_metrics["mae"]),
                "raw_r2": round_metric(raw_metrics["r2"]),
                "raw_pearson": round_metric(raw_metrics["pearson"]),
                "tuned_rmse": round_metric(tuned_metrics["rmse"]),
                "tuned_mae": round_metric(tuned_metrics["mae"]),
                "tuned_r2": round_metric(tuned_metrics["r2"]),
                "tuned_pearson": round_metric(tuned_metrics["pearson"]),
                "embedding_npy": str(embedding_npy.relative_to(ROOT)),
                "embedding_npz": str(embedding_npz.relative_to(ROOT)),
                "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            }
        )
        if math.isfinite(raw_metrics["rmse"]) and tuned_metrics["rmse"] > raw_metrics["rmse"]:
            row["status"] = "warning"
            row["notes"] = (
                f"{row['notes']}; tuned head did not beat raw Ridge in OOF CV "
                f"({tuned_metrics['rmse']:.4f} vs {raw_metrics['rmse']:.4f})"
            ).strip("; ")
    except Exception as e:
        row["status"] = "error"
        row["notes"] = f"{row['notes']}; {type(e).__name__}: {e}".strip("; ")
        cleanup_torch()
    return row


def write_summary(run_dir: Path, rows: Sequence[Dict[str, Any]], args: argparse.Namespace) -> None:
    df = pd.DataFrame(rows)
    ok_df = df[df["status"].isin(["ok", "warning"])].copy() if not df.empty else df
    if not ok_df.empty:
        ok_df["_sort_rmse"] = pd.to_numeric(ok_df["tuned_rmse"], errors="coerce")
        ok_df = ok_df.sort_values(["_sort_rmse", "model_key"], na_position="last")

    lines: List[str] = []
    lines.append("# Text Semantic Fine-tune Results")
    lines.append("")
    lines.append(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Data: `{args.data_json}`")
    lines.append(f"Samples: `{rows[0].get('n_samples', '') if rows else 0}`")
    lines.append(f"Design: frozen local text encoder + supervised `{args.target_dim}`-d projection/regression head.")
    lines.append("")
    if not ok_df.empty:
        best = ok_df.iloc[0].to_dict()
        lines.append("## Recommendation")
        lines.append("")
        lines.append(
            "- Best tuned OOF result: `{}` with RMSE={}, MAE={}, R2={}, Pearson={}.".format(
                best.get("model_key", ""),
                best.get("tuned_rmse", ""),
                best.get("tuned_mae", ""),
                best.get("tuned_r2", ""),
                best.get("tuned_pearson", ""),
            )
        )
        lines.append(f"- Its 768-d embeddings: `{best.get('embedding_npy', '')}`")
        lines.append("")
    lines.append("## Results")
    lines.append("")
    cols = [
        "model_key",
        "status",
        "n_samples",
        "raw_dim",
        "target_dim",
        "raw_rmse",
        "tuned_rmse",
        "tuned_mae",
        "tuned_r2",
        "tuned_pearson",
        "embedding_npy",
        "notes",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for row in rows:
        values = []
        for col in cols:
            value = str(row.get(col, ""))
            value = value.replace("|", "\\|").replace("\n", " ")
            if col == "notes" and len(value) > 180:
                value = value[:177] + "..."
            values.append(value)
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `text_finetune_results_latest.csv`: all model-level metrics.")
    lines.append("- `models/<model_key>/embeddings_768.npy`: final 768-d embeddings for the scored 330 cases.")
    lines.append("- `models/<model_key>/embedding_index.csv`: row mapping for the embedding matrix.")
    lines.append("- `models/<model_key>/predictions.csv`: raw Ridge and tuned OOF predictions.")
    lines.append("- `models/<model_key>/projection_head.pt`: projector/regression head and scalers.")
    (run_dir / "TEXT_FINETUNE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


RESULT_FIELDS = [
    "model_key",
    "model",
    "status",
    "n_samples",
    "raw_dim",
    "target_dim",
    "encode_backend",
    "encode_sec",
    "tune_sec",
    "raw_rmse",
    "raw_mae",
    "raw_r2",
    "raw_pearson",
    "tuned_rmse",
    "tuned_mae",
    "tuned_r2",
    "tuned_pearson",
    "embedding_npy",
    "embedding_npz",
    "checkpoint",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a supervised 768-d projection head for every local text semantic model, "
            "then export comparable embeddings and CV results."
        )
    )
    parser.add_argument("--data-json", type=Path, default=DEFAULT_DATA_JSON)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--model-paths", type=Path, default=DEFAULT_MODEL_PATHS)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--sample-size", type=int, default=0, help="0 means all usable scored samples.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--text-batch-size", type=int, default=1)
    parser.add_argument("--models", nargs="+", default=None, help="Optional text model keys to run.")
    parser.add_argument("--target-dim", type=int, default=768)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--head-batch-size", type=int, default=64)
    parser.add_argument("--head-device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--fallback-auto-model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fallback-pooling", choices=["auto", "mean", "last", "cls"], default="auto")
    parser.add_argument("--show-progress", action="store_true")
    parser.add_argument("--allow-large-on-cpu", action="store_true")
    parser.add_argument("--extra-transcripts", type=Path, default=DEFAULT_EXTRA_TRANSCRIPTS)
    parser.add_argument("--encode-extra-transcripts", action="store_true")
    parser.add_argument("--max-extra-transcripts", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_json = resolve_path(args.data_json)
    args.audio_root = resolve_path(args.audio_root)
    args.model_paths = resolve_path(args.model_paths)
    args.results_dir = resolve_path(args.results_dir)
    args.extra_transcripts = resolve_path(args.extra_transcripts)
    device = select_device(args.device)
    set_seed(args.seed)

    run_name = args.run_name or f"text_finetune_{now_stamp()}"
    run_dir = args.results_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    entries = load_entries(args.data_json, args.audio_root, args.sample_size, args.seed)
    if not entries:
        raise RuntimeError("No usable scored entries found.")
    y = np.array([float(e["_score"]) for e in entries], dtype=np.float64)

    extra_items = []
    if args.encode_extra_transcripts:
        extra_items = load_extra_transcripts(args.extra_transcripts, limit=args.max_extra_transcripts)

    model_paths = load_model_paths(args.model_paths)
    text_specs, _ = build_model_specs(model_paths)
    if args.models:
        wanted = set(args.models)
        text_specs = [spec for spec in text_specs if spec.key in wanted]
        missing = sorted(wanted - {spec.key for spec in text_specs})
        if missing:
            raise RuntimeError(f"Unknown text model keys: {missing}")

    run_config = {
        "root": str(ROOT),
        "data_json": str(args.data_json),
        "audio_root": str(args.audio_root),
        "model_paths": str(args.model_paths),
        "device": device,
        "dtype": args.dtype,
        "sample_size": len(entries),
        "target_dim": args.target_dim,
        "folds": args.folds,
        "epochs": args.epochs,
        "seed": args.seed,
        "models": [spec.key for spec in text_specs],
        "encode_extra_transcripts": args.encode_extra_transcripts,
        "extra_transcripts": str(args.extra_transcripts),
        "extra_count": len(extra_items),
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[TextFineTune] run_dir={run_dir} device={device} dtype={args.dtype} "
        f"samples={len(entries)} target_dim={args.target_dim}"
    )
    if extra_items:
        print(f"[TextFineTune] extra transcript embeddings enabled: {len(extra_items)} items")

    rows: List[Dict[str, Any]] = []
    for spec in text_specs:
        print(f"[TextFineTune] {spec.key} / {spec.name}")
        row = run_one_model(spec, entries, y, extra_items, args, device, run_dir)
        rows.append(row)
        write_csv(run_dir / "text_finetune_results_latest.csv", rows, RESULT_FIELDS)
        write_summary(run_dir, rows, args)
        print(
            f"  -> {row['status']} raw_rmse={row.get('raw_rmse', '')} "
            f"tuned_rmse={row.get('tuned_rmse', '')} embeddings={row.get('embedding_npy', '')}"
        )

    timestamp = now_stamp()
    write_csv(run_dir / f"text_finetune_results_{timestamp}.csv", rows, RESULT_FIELDS)
    write_csv(run_dir / "text_finetune_results_latest.csv", rows, RESULT_FIELDS)
    write_summary(run_dir, rows, args)
    print(f"[TextFineTune] wrote {run_dir / 'TEXT_FINETUNE_SUMMARY.md'}")
    print(f"[TextFineTune] wrote {run_dir / 'text_finetune_results_latest.csv'}")


if __name__ == "__main__":
    main()
