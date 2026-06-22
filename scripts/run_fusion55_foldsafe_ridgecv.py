import argparse
import csv
import io
import json
import math
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def read_csv_from_zip(zf: zipfile.ZipFile, name: str) -> List[Dict[str, str]]:
    with zf.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.std(y_true) <= 1e-12 or np.std(y_pred) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": math.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "pearson": pearson_corr(y_true, y_pred),
    }


def load_fusion_zip(delivery_zip: Path, fusion_zip: Path) -> Tuple[Path, tempfile.TemporaryDirectory | None]:
    if fusion_zip.exists() and fusion_zip.is_file():
        return fusion_zip, None
    if not delivery_zip.exists():
        raise RuntimeError(f"Delivery zip not found: {delivery_zip}")
    tmp = tempfile.TemporaryDirectory(prefix="fusion55_ridgecv_")
    tmp_dir = Path(tmp.name)
    with zipfile.ZipFile(delivery_zip) as zf:
        zf.extract("fusion55_task_embeddings.zip", tmp_dir)
    return tmp_dir / "fusion55_task_embeddings.zip", tmp


def feature_matrix(data: Any, mode: str) -> np.ndarray:
    text_x = data["text_raw_encoder_embeddings"].astype(np.float32)
    audio_x = data["audio_task_combo_raw_encoder_embeddings"].astype(np.float32)
    if mode == "text_only":
        return text_x
    if mode == "audio_only":
        return audio_x
    if mode == "concat_fusion":
        return np.concatenate([text_x, audio_x], axis=1).astype(np.float32)
    raise ValueError(f"Unknown mode: {mode}")


def fold_safe_ridgecv_predict(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    alphas: np.ndarray,
) -> Tuple[np.ndarray, List[Dict[str, Any]], str]:
    preds = np.zeros(len(y), dtype=np.float64)
    fold_rows: List[Dict[str, Any]] = []
    chosen_alphas: List[str] = []
    for fold in sorted(int(x) for x in np.unique(folds)):
        val_idx = np.where(folds == fold)[0]
        train_idx = np.where(folds != fold)[0]
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[val_idx])
        preds[val_idx] = pred
        alpha = float(model.named_steps["ridgecv"].alpha_)
        chosen_alphas.append(str(alpha))
        row = {
            "fold": fold,
            "train_n": int(len(train_idx)),
            "val_n": int(len(val_idx)),
            "chosen_alpha": alpha,
        }
        row.update({k: round(v, 6) for k, v in metric_dict(y[val_idx], pred).items()})
        fold_rows.append(row)
    return preds, fold_rows, "/".join(chosen_alphas)


def prediction_rows(index_rows: Sequence[Dict[str, str]], y: np.ndarray, folds: np.ndarray, preds: np.ndarray) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(index_rows):
        rows.append(
            {
                "row_index": i,
                "person": row.get("person", ""),
                "group": row.get("group", ""),
                "orig_id": row.get("orig_id", ""),
                "score": float(y[i]),
                "fold": int(folds[i]),
                "ridgecv_oof_pred": float(preds[i]),
                "error": float(preds[i] - y[i]),
                "abs_error": float(abs(preds[i] - y[i])),
            }
        )
    return rows


def pack_output(run_dir: Path, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in run_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(run_dir).as_posix())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerun all fusion55 schemes with fold-safe StandardScaler + RidgeCV.")
    parser.add_argument("--delivery-zip", type=Path, default=ROOT / "complete232_delivery_20260601_143014.zip")
    parser.add_argument("--fusion-zip", type=Path, default=Path(""))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results" / f"fusion55_ridgecv_{time.strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--mode", choices=["concat_fusion", "text_only", "audio_only", "all"], default="concat_fusion")
    parser.add_argument("--alphas", default="0.1,1,10,100,1000,10000")
    parser.add_argument("--pack-out", type=Path, default=Path(""))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    delivery_zip = resolve_path(args.delivery_zip)
    fusion_arg = str(args.fusion_zip)
    fusion_zip_arg = resolve_path(args.fusion_zip) if fusion_arg not in {"", "."} else Path("")
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_out = resolve_path(args.pack_out) if str(args.pack_out) not in {"", "."} else out_dir.with_suffix(".zip")
    alphas = np.asarray([float(x.strip()) for x in args.alphas.split(",") if x.strip()], dtype=np.float64)
    modes = ["text_only", "audio_only", "concat_fusion"] if args.mode == "all" else [args.mode]

    fusion_zip, tmp = load_fusion_zip(delivery_zip, fusion_zip_arg)
    result_rows: List[Dict[str, Any]] = []
    all_fold_rows: List[Dict[str, Any]] = []
    try:
        with zipfile.ZipFile(fusion_zip) as zf:
            manifest = read_csv_from_zip(zf, "MANIFEST.csv")
            for item in manifest:
                data = np.load(io.BytesIO(zf.open(item["data_npz"]).read()))
                y = data["score"].astype(np.float64)
                folds = data["fold"].astype(np.int64)
                index_rows = read_csv_from_zip(zf, item["rows_csv"])
                for mode in modes:
                    X = feature_matrix(data, mode)
                    preds, fold_rows, chosen_alphas = fold_safe_ridgecv_predict(X, y, folds, alphas)
                    metrics = metric_dict(y, preds)
                    method = item["method"]
                    combo = item["combo"]
                    pred_name = f"{method}__{combo}__{mode}_predictions.csv"
                    fold_name = f"{method}__{combo}__{mode}_fold_metrics.csv"
                    pred_path = out_dir / "predictions" / pred_name
                    fold_path = out_dir / "fold_metrics" / fold_name
                    write_csv(
                        pred_path,
                        prediction_rows(index_rows, y, folds, preds),
                        ["row_index", "person", "group", "orig_id", "score", "fold", "ridgecv_oof_pred", "error", "abs_error"],
                    )
                    for fold_row in fold_rows:
                        fold_row.update({"method": method, "combo": combo, "mode": mode})
                    write_csv(
                        fold_path,
                        fold_rows,
                        ["method", "combo", "mode", "fold", "train_n", "val_n", "chosen_alpha", "rmse", "mae", "r2", "pearson"],
                    )
                    all_fold_rows.extend(fold_rows)
                    result_rows.append(
                        {
                            "method": method,
                            "combo": combo,
                            "mode": mode,
                            "text_model": item["text_model"],
                            "audio_model": item["audio_model"],
                            "n_samples": int(len(y)),
                            "text_dim": item["text_dim"],
                            "audio_dim": item["audio_dim"],
                            "feature_dim": int(X.shape[1]),
                            "rmse": round(metrics["rmse"], 4),
                            "mae": round(metrics["mae"], 4),
                            "r2": round(metrics["r2"], 4),
                            "pearson": round(metrics["pearson"], 4),
                            "chosen_alphas": chosen_alphas,
                            "prediction_csv": pred_path.relative_to(out_dir).as_posix(),
                            "fold_metrics_csv": fold_path.relative_to(out_dir).as_posix(),
                            "source_npz": item["data_npz"],
                        }
                    )
    finally:
        if tmp is not None:
            tmp.cleanup()

    result_rows.sort(key=lambda row: float(row["r2"]), reverse=True)
    result_fields = [
        "method",
        "combo",
        "mode",
        "text_model",
        "audio_model",
        "n_samples",
        "text_dim",
        "audio_dim",
        "feature_dim",
        "rmse",
        "mae",
        "r2",
        "pearson",
        "chosen_alphas",
        "prediction_csv",
        "fold_metrics_csv",
        "source_npz",
    ]
    write_csv(out_dir / "fusion55_ridgecv_results.csv", result_rows, result_fields)
    write_csv(
        out_dir / "fusion55_ridgecv_fold_metrics.csv",
        all_fold_rows,
        ["method", "combo", "mode", "fold", "train_n", "val_n", "chosen_alpha", "rmse", "mae", "r2", "pearson"],
    )
    readme = {
        "strategy": "For each outer fold, fit StandardScaler and RidgeCV only on fold != k, then predict fold == k.",
        "mode": args.mode,
        "alphas": alphas.tolist(),
        "delivery_zip": str(delivery_zip),
        "fusion_zip": str(fusion_zip),
        "leakage_note": "No scaler, alpha selection, or regression fit uses validation rows.",
    }
    (out_dir / "README.json").write_text(json.dumps(readme, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Fusion55 RidgeCV Results", "", "| Rank | Method | Combo | Mode | R2 | RMSE | Pearson |", "|---:|---|---|---|---:|---:|---:|"]
    for i, row in enumerate(result_rows[:20], start=1):
        md.append(f"| {i} | {row['method']} | {row['combo']} | {row['mode']} | {row['r2']} | {row['rmse']} | {row['pearson']} |")
    (out_dir / "TOP_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pack_output(out_dir, pack_out)
    print(f"[Fusion55RidgeCV] wrote {out_dir}")
    print(f"[Fusion55RidgeCV] packed {pack_out}")
    for row in result_rows[:10]:
        print(f"{row['method']} {row['combo']} {row['mode']} R2={row['r2']} RMSE={row['rmse']} Pearson={row['pearson']}")


if __name__ == "__main__":
    main()
