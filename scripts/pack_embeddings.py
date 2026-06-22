import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def latest_run(base: Path) -> Optional[Path]:
    if not base.exists():
        return None
    runs = [p for p in base.iterdir() if p.is_dir()]
    if not runs:
        return None
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0]


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_text(rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> str:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fields), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    return buf.getvalue()


def zip_name(*parts: str) -> str:
    return "/".join(part.strip("/\\") for part in parts if part)


def add_file(zf: zipfile.ZipFile, src: Path, arcname: str, added: set) -> bool:
    if not src.exists() or not src.is_file():
        return False
    arcname = arcname.replace("\\", "/")
    if arcname in added:
        return False
    zf.write(src, arcname)
    added.add(arcname)
    return True


def resolve_embedding_path(run_dir: Path, value: str) -> Path:
    if not value or value.lower() == "nan":
        return Path("")
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = [
        ROOT / path,
        run_dir / path,
        run_dir / "models" / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (ROOT / path).resolve()


def collect_run(
    run_dir: Path,
    modality: str,
    include_failed: bool,
    include_checkpoints: bool,
) -> Tuple[List[Dict[str, Any]], List[Tuple[Path, str]]]:
    result_csv = run_dir / f"{modality}_finetune_results_latest.csv"
    summary_md = run_dir / ("TEXT_FINETUNE_SUMMARY.md" if modality == "text" else "AUDIO_FINETUNE_SUMMARY.md")
    rows = read_csv(result_csv)
    manifest_rows: List[Dict[str, Any]] = []
    files: List[Tuple[Path, str]] = []

    if result_csv.exists():
        files.append((result_csv, zip_name(modality, run_dir.name, result_csv.name)))
    if summary_md.exists():
        files.append((summary_md, zip_name(modality, run_dir.name, summary_md.name)))
    if (run_dir / "run_config.json").exists():
        files.append((run_dir / "run_config.json", zip_name(modality, run_dir.name, "run_config.json")))

    for row in rows:
        status = str(row.get("status", ""))
        model_key = str(row.get("model_key", "")).strip()
        if not model_key:
            continue
        model_dir = run_dir / "models" / model_key
        include_model_files = status == "ok" or include_failed

        entry = {
            "modality": modality,
            "run_name": run_dir.name,
            "model_key": model_key,
            "model": row.get("model", ""),
            "status": status,
            "n_samples": row.get("n_samples", ""),
            "raw_dim": row.get("raw_dim", ""),
            "target_dim": row.get("target_dim", ""),
            "raw_rmse": row.get("raw_rmse", ""),
            "tuned_rmse": row.get("tuned_rmse", ""),
            "tuned_gain_rmse": row.get("tuned_gain_rmse", ""),
            "tuned_mae": row.get("tuned_mae", ""),
            "tuned_r2": row.get("tuned_r2", ""),
            "tuned_pearson": row.get("tuned_pearson", ""),
            "raw_embedding_npy": "",
            "raw_embedding_npz": "",
            "raw_embedding_index": "",
            "embedding_npy": "",
            "embedding_npz": "",
            "embedding_index": "",
            "notes": row.get("notes", ""),
        }

        if include_model_files:
            for field, filename in [
                ("raw_embedding_npy", "raw_encoder_embeddings.npy"),
                ("raw_embedding_npz", "raw_encoder_embeddings.npz"),
                ("embedding_npy", "embeddings_768.npy"),
                ("embedding_npz", "embeddings_768.npz"),
            ]:
                src = resolve_embedding_path(run_dir, str(row.get(field, "")))
                if not src.exists():
                    src = model_dir / filename
                arc = zip_name(modality, run_dir.name, "models", model_key, filename)
                if src.exists():
                    files.append((src, arc))
                    entry[field] = arc

            for filename in ["raw_embedding_index.csv", "embedding_index.csv", "predictions.csv", "fold_metrics.csv", "metrics.json"]:
                src = model_dir / filename
                arc = zip_name(modality, run_dir.name, "models", model_key, filename)
                if src.exists():
                    files.append((src, arc))
                    if filename == "raw_embedding_index.csv":
                        entry["raw_embedding_index"] = arc
                    if filename == "embedding_index.csv":
                        entry["embedding_index"] = arc

            if include_checkpoints:
                src = model_dir / "projection_head.pt"
                arc = zip_name(modality, run_dir.name, "models", model_key, "projection_head.pt")
                if src.exists():
                    files.append((src, arc))

        manifest_rows.append(entry)

    return manifest_rows, files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package exported 768-d text/audio embeddings into one zip.")
    parser.add_argument("--text-run", action="append", default=[], help="Text run name or path. May be repeated or comma-separated. Uses latest if omitted and not --audio-only.")
    parser.add_argument("--audio-run", action="append", default=[], help="Audio run name or path. May be repeated or comma-separated.")
    parser.add_argument("--out", default="", help="Output zip path. Defaults to packaged_embeddings_<timestamp>.zip")
    parser.add_argument("--include-audio", action="store_true", help="Also include latest audio_finetune run when --audio-run is omitted.")
    parser.add_argument("--audio-only", action="store_true", help="Package audio runs without requiring a text fine-tune run.")
    parser.add_argument("--include-failed", action="store_true", help="Include metadata for failed/skipped models; ok models are always included.")
    parser.add_argument("--include-checkpoints", action="store_true", help="Include projection_head.pt files. Off by default to keep the package smaller.")
    return parser.parse_args()


def run_from_arg(value: str, base: Path) -> Optional[Path]:
    if value:
        path = Path(value)
        if not path.is_absolute():
            if (base / path).exists():
                path = base / path
            else:
                path = ROOT / path
        return path.resolve()
    return latest_run(base)


def expand_run_args(values: Sequence[str]) -> List[str]:
    expanded: List[str] = []
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                expanded.append(item)
    return expanded


def main() -> None:
    args = parse_args()
    text_base = ROOT / "benchmarks" / "results" / "text_finetune"
    audio_base = ROOT / "benchmarks" / "results" / "audio_finetune"
    text_run_args = expand_run_args(args.text_run)
    audio_run_args = expand_run_args(args.audio_run)
    if args.audio_only and not audio_run_args:
        args.include_audio = True

    text_runs: List[Path] = []
    if not args.audio_only:
        if text_run_args:
            text_runs = [run_from_arg(value, text_base) for value in text_run_args if run_from_arg(value, text_base) is not None]
        else:
            latest_text = latest_run(text_base)
            if latest_text is not None:
                text_runs = [latest_text]
    audio_runs: List[Path] = []
    if audio_run_args:
        audio_runs = [run_from_arg(value, audio_base) for value in audio_run_args if run_from_arg(value, audio_base) is not None]
    elif args.include_audio:
        latest_audio = latest_run(audio_base)
        if latest_audio is not None:
            audio_runs = [latest_audio]

    if not args.audio_only and not text_runs:
        raise RuntimeError("No text run found. Pass --text-run text_finetune_full_v3 or a full run path.")
    if args.audio_only and not audio_runs:
        raise RuntimeError("No audio run found. Pass --audio-run or use --include-audio after running audio fine-tuning.")

    timestamp = __import__("time").strftime("%Y%m%d_%H%M%S")
    out_path = resolve_path(args.out) if args.out else ROOT / "benchmarks" / "results" / f"packaged_embeddings_{timestamp}.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    files: List[Tuple[Path, str]] = []
    for text_run in text_runs:
        if not text_run.exists():
            raise RuntimeError(f"Text run not found: {text_run}")
        text_rows, text_files = collect_run(text_run, "text", include_failed=args.include_failed, include_checkpoints=args.include_checkpoints)
        manifest_rows.extend(text_rows)
        files.extend(text_files)

    for audio_run in audio_runs:
        if not audio_run.exists():
            raise RuntimeError(f"Audio run not found: {audio_run}")
        audio_rows, audio_files = collect_run(audio_run, "audio", include_failed=args.include_failed, include_checkpoints=args.include_checkpoints)
        manifest_rows.extend(audio_rows)
        files.extend(audio_files)
    if not manifest_rows:
        raise RuntimeError("No embedding metadata found to package.")

    manifest_fields = [
        "modality",
        "run_name",
        "model_key",
        "model",
        "status",
        "n_samples",
        "raw_dim",
        "target_dim",
        "raw_rmse",
        "tuned_rmse",
        "tuned_gain_rmse",
        "tuned_mae",
        "tuned_r2",
        "tuned_pearson",
        "raw_embedding_npy",
        "raw_embedding_npz",
        "raw_embedding_index",
        "embedding_npy",
        "embedding_npz",
        "embedding_index",
        "notes",
    ]
    readme = {
        "created_by": "scripts/pack_embeddings.py",
        "project_root": str(ROOT),
        "text_runs": [str(run) for run in text_runs],
        "audio_runs": [str(run) for run in audio_runs],
        "include_failed": args.include_failed,
        "include_checkpoints": args.include_checkpoints,
        "note": "raw_encoder_embeddings.* are frozen-encoder features for fusion CV. embeddings_768.* are supervised projection-head features. Use each model's *_embedding_index.csv to map rows to person/group/orig_id/score.",
    }

    added = set()
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("MANIFEST.csv", write_csv_text(manifest_rows, manifest_fields))
        zf.writestr("README.json", json.dumps(readme, ensure_ascii=False, indent=2))
        for src, arc in files:
            add_file(zf, src, arc, added)

    ok_embeddings = sum(1 for row in manifest_rows if row.get("status") == "ok" and row.get("embedding_npy"))
    ok_raw_embeddings = sum(1 for row in manifest_rows if row.get("status") == "ok" and row.get("raw_embedding_npy"))
    print(f"[PackEmbeddings] wrote {out_path}")
    print(f"[PackEmbeddings] manifest rows={len(manifest_rows)}, ok raw embeddings={ok_raw_embeddings}, ok 768 embeddings={ok_embeddings}")


if __name__ == "__main__":
    main()
