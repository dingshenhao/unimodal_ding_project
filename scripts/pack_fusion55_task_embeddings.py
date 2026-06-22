import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks"
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from fold_split_utils import sample_key  # noqa: E402
from task_subset_utils import TASKS  # noqa: E402


METHOD_SPECS = [
    {"method": "F", "text_model": "kalm_embedding_v2_5", "audio_model": "wavlm_large"},
    {"method": "L_siglip2_soft_token_t4_a4", "text_model": "bge_multilingual_gemma2", "audio_model": "lco_embedding_omni_7b"},
    {"method": "E_PLS", "text_model": "kalm_embedding_v2_5", "audio_model": "xeus"},
    {"method": "C", "text_model": "kalm_embedding_v2_5", "audio_model": "xeus"},
    {"method": "G_Ridge", "text_model": "kalm_embedding_v2_5", "audio_model": "wavlm_large"},
]

COMBOS = ["AB", "AC", "AD", "BC", "BD", "CD", "ABC", "ABD", "ACD", "BCD", "ABCD"]
TASK_BY_LABEL = {str(info["label"]): key for key, info in TASKS.items()}


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_text(rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(fields), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    return out.getvalue()


def expand_values(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                out.append(item)
    return out


def resolve_run(value: str, base: Path) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        return raw
    if (base / raw).exists():
        return (base / raw).resolve()
    return (ROOT / raw).resolve()


def latest_runs(base: Path, limit: int = 3) -> List[Path]:
    if not base.exists():
        return []
    runs = [p for p in base.iterdir() if p.is_dir()]
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[:limit]


def find_model_dir(run_dirs: Sequence[Path], model_key: str) -> Path:
    for run_dir in run_dirs:
        candidate = run_dir / "models" / model_key
        if candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find model `{model_key}` under runs: {[str(p) for p in run_dirs]}")


def ensure_finite(name: str, arr: np.ndarray) -> None:
    if arr.ndim != 2:
        raise RuntimeError(f"{name} must be a 2-D array, got shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise RuntimeError(f"{name} contains NaN or Inf values")


def load_text_embedding(text_runs: Sequence[Path], model_key: str) -> Tuple[np.ndarray, List[Dict[str, str]], Path]:
    model_dir = find_model_dir(text_runs, model_key)
    npy = model_dir / "raw_encoder_embeddings.npy"
    index_csv = model_dir / "raw_embedding_index.csv"
    if not npy.exists() or not index_csv.exists():
        raise RuntimeError(f"Missing raw text embedding or index for {model_key}: {model_dir}")
    X = np.load(npy).astype(np.float32)
    ensure_finite(f"text {model_key}", X)
    rows = read_csv(index_csv)
    if len(rows) != X.shape[0]:
        raise RuntimeError(f"Text row count mismatch for {model_key}: index={len(rows)} array={X.shape[0]}")
    return X, rows, model_dir


def load_audio_task_embeddings(audio_runs: Sequence[Path], model_key: str) -> Tuple[Dict[str, np.ndarray], List[Dict[str, str]], Path]:
    model_dir = find_model_dir(audio_runs, model_key)
    task_arrays: Dict[str, np.ndarray] = {}
    base_rows: List[Dict[str, str]] = []
    base_keys: List[Tuple[str, str, str]] = []
    for task_key in TASKS:
        task_dir = model_dir / "tasks" / task_key
        npy = task_dir / "raw_encoder_embeddings.npy"
        index_csv = task_dir / "raw_embedding_index.csv"
        if not npy.exists() or not index_csv.exists():
            raise RuntimeError(f"Missing raw audio task embedding or index for {model_key}/{task_key}: {task_dir}")
        X = np.load(npy).astype(np.float32)
        ensure_finite(f"audio {model_key} {task_key}", X)
        rows = read_csv(index_csv)
        if len(rows) != X.shape[0]:
            raise RuntimeError(f"Audio row count mismatch for {model_key}/{task_key}: index={len(rows)} array={X.shape[0]}")
        keys = [sample_key(row) for row in rows]
        if not base_rows:
            base_rows = rows
            base_keys = keys
        elif keys != base_keys:
            raise RuntimeError(f"Audio task row order mismatch for {model_key}/{task_key}")
        task_arrays[task_key] = X
    return task_arrays, base_rows, model_dir


def rows_to_keys(rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    return [sample_key(row) for row in rows]


def aligned_fold_rows(fold_split_file: Path, expected_rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    fold_rows = read_csv(fold_split_file)
    fold_by_key = {sample_key(row): row for row in fold_rows}
    out: List[Dict[str, str]] = []
    for i, row in enumerate(expected_rows):
        key = sample_key(row)
        if key not in fold_by_key:
            raise RuntimeError(f"Fold split does not include row {i}: {key}")
        item = dict(fold_by_key[key])
        item["row_index"] = str(i)
        out.append(item)
    return out


def npz_bytes(**arrays: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack the 11 task-combo x 5 method raw embeddings for downstream fusion.")
    parser.add_argument("--text-run", action="append", default=[], help="Text fine-tune run name/path. May be repeated or comma-separated.")
    parser.add_argument("--audio-task-run", action="append", default=[], help="Audio task-combination run name/path. May be repeated or comma-separated.")
    parser.add_argument("--fold-split-file", type=Path, default=ROOT / "configs" / "fold_split_5fold_seed42_complete_tasks_232.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results" / "fusion55_task_embeddings.zip")
    parser.add_argument("--use-latest-if-empty", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text_base = ROOT / "benchmarks" / "results" / "text_finetune"
    audio_base = ROOT / "benchmarks" / "results" / "audio_task_combinations"
    text_values = expand_values(args.text_run)
    audio_values = expand_values(args.audio_task_run)
    if not text_values and args.use_latest_if_empty:
        text_runs = latest_runs(text_base, limit=2)
    else:
        text_runs = [resolve_run(value, text_base) for value in text_values]
    if not audio_values and args.use_latest_if_empty:
        audio_runs = latest_runs(audio_base, limit=4)
    else:
        audio_runs = [resolve_run(value, audio_base) for value in audio_values]
    if not text_runs:
        raise RuntimeError("No text runs provided. Pass --text-run.")
    if not audio_runs:
        raise RuntimeError("No audio task-combination runs provided. Pass --audio-task-run.")
    for run in text_runs + audio_runs:
        if not run.exists():
            raise RuntimeError(f"Run directory not found: {run}")

    fold_split_file = resolve_path(args.fold_split_file)
    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    text_cache: Dict[str, Tuple[np.ndarray, List[Dict[str, str]], Path]] = {}
    audio_cache: Dict[str, Tuple[Dict[str, np.ndarray], List[Dict[str, str]], Path]] = {}
    manifest_rows: List[Dict[str, Any]] = []
    method_rows: List[Dict[str, Any]] = []

    added_reference = False
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for method_spec in METHOD_SPECS:
            method = method_spec["method"]
            text_model = method_spec["text_model"]
            audio_model = method_spec["audio_model"]
            method_rows.append(method_spec)
            if text_model not in text_cache:
                text_cache[text_model] = load_text_embedding(text_runs, text_model)
            if audio_model not in audio_cache:
                audio_cache[audio_model] = load_audio_task_embeddings(audio_runs, audio_model)
            text_X, text_rows, text_dir = text_cache[text_model]
            audio_tasks, audio_rows, audio_dir = audio_cache[audio_model]
            text_keys = rows_to_keys(text_rows)
            audio_keys = rows_to_keys(audio_rows)
            if text_keys != audio_keys:
                raise RuntimeError(f"Text/audio row order mismatch for method={method} text={text_model} audio={audio_model}")
            fold_rows = aligned_fold_rows(fold_split_file, text_rows)
            folds = np.asarray([int(row["fold"]) for row in fold_rows], dtype=np.int64)
            scores = np.asarray([float(row.get("score", text_rows[i].get("score", ""))) for i, row in enumerate(fold_rows)], dtype=np.float32)
            row_csv_rows = [
                {
                    "row_index": i,
                    "person": text_rows[i].get("person", ""),
                    "group": text_rows[i].get("group", ""),
                    "orig_id": text_rows[i].get("orig_id", ""),
                    "score": float(scores[i]),
                    "fold": int(folds[i]),
                }
                for i in range(len(text_rows))
            ]
            if not added_reference:
                zf.writestr("fold_split_used.csv", write_csv_text(fold_rows, list(fold_rows[0].keys())))
                zf.writestr("row_index.csv", write_csv_text(row_csv_rows, ["row_index", "person", "group", "orig_id", "score", "fold"]))
                added_reference = True

            for combo in COMBOS:
                task_keys = [TASK_BY_LABEL[label] for label in combo]
                audio_X = np.concatenate([audio_tasks[task_key] for task_key in task_keys], axis=1).astype(np.float32)
                ensure_finite(f"audio combo {audio_model} {combo}", audio_X)
                scheme_dir = f"schemes/{method}__{combo}"
                data_arc = f"{scheme_dir}/scheme_data.npz"
                rows_arc = f"{scheme_dir}/rows.csv"
                meta_arc = f"{scheme_dir}/metadata.json"
                zf.writestr(
                    data_arc,
                    npz_bytes(
                        text_raw_encoder_embeddings=text_X.astype(np.float32),
                        audio_task_combo_raw_encoder_embeddings=audio_X,
                        score=scores,
                        fold=folds,
                    ),
                )
                zf.writestr(rows_arc, write_csv_text(row_csv_rows, ["row_index", "person", "group", "orig_id", "score", "fold"]))
                meta = {
                    "method": method,
                    "combo": combo,
                    "tasks": task_keys,
                    "text_model": text_model,
                    "audio_model": audio_model,
                    "n_samples": int(text_X.shape[0]),
                    "text_dim": int(text_X.shape[1]),
                    "audio_dim": int(audio_X.shape[1]),
                    "text_source_dir": str(text_dir),
                    "audio_source_dir": str(audio_dir),
                    "embedding_layer": "raw frozen encoder embedding, before ProjectionRegressor",
                    "leakage_rule": "For fold k, train on fold != k and validate on fold == k. Fit all scalers, projections, feature selectors, and fusion models on the training rows only.",
                }
                zf.writestr(meta_arc, json.dumps(meta, ensure_ascii=False, indent=2))
                manifest_rows.append(
                    {
                        "method": method,
                        "combo": combo,
                        "text_model": text_model,
                        "audio_model": audio_model,
                        "n_samples": int(text_X.shape[0]),
                        "text_dim": int(text_X.shape[1]),
                        "audio_dim": int(audio_X.shape[1]),
                        "data_npz": data_arc,
                        "rows_csv": rows_arc,
                        "metadata_json": meta_arc,
                    }
                )

        manifest_fields = ["method", "combo", "text_model", "audio_model", "n_samples", "text_dim", "audio_dim", "data_npz", "rows_csv", "metadata_json"]
        method_fields = ["method", "text_model", "audio_model"]
        zf.writestr("MANIFEST.csv", write_csv_text(manifest_rows, manifest_fields))
        zf.writestr("METHODS.csv", write_csv_text(method_rows, method_fields))
        readme = """# Fusion 55 Task Embedding Package

This package contains 11 audio task combinations x 5 method settings = 55 ready-to-load schemes.

Each `schemes/<method>__<combo>/scheme_data.npz` contains:
- `text_raw_encoder_embeddings`: text raw encoder embedding, before ProjectionRegressor
- `audio_task_combo_raw_encoder_embeddings`: concatenated A/B/C/D task raw audio embeddings, before ProjectionRegressor
- `score`: MoCA target
- `fold`: fixed 5-fold assignment

Use `fold == k` as validation and `fold != k` as training. Fit every supervised step only on the training rows inside that fold, including scaler, PCA/PLS/projection, feature selection, fusion model, and hyperparameter tuning.

Do not re-split the data and do not fit preprocessing on all 232 samples before cross-validation.
"""
        zf.writestr("README.md", readme)

    print(f"[Fusion55Pack] wrote {out_path}")
    print(f"[Fusion55Pack] schemes={len(manifest_rows)} text_runs={[str(p) for p in text_runs]} audio_runs={[str(p) for p in audio_runs]}")


if __name__ == "__main__":
    main()
