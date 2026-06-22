import argparse
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def add_if_exists(zf: zipfile.ZipFile, path: Path, arcname: str) -> None:
    if path.exists() and path.is_file():
        zf.write(path, arcname)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bundle the complete-232 unimodal embeddings package and fusion-55 package for handoff.")
    parser.add_argument("--text-audio-package", type=Path, required=True)
    parser.add_argument("--fusion55-package", type=Path, required=True)
    parser.add_argument("--fold-split-file", type=Path, default=ROOT / "configs" / "fold_split_5fold_seed42_complete_tasks_232.csv")
    parser.add_argument("--availability-file", type=Path, default=ROOT / "configs" / "task_availability_complete_tasks_232.csv")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text_audio_package = resolve_path(args.text_audio_package)
    fusion55_package = resolve_path(args.fusion55_package)
    fold_split_file = resolve_path(args.fold_split_file)
    availability_file = resolve_path(args.availability_file)
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not text_audio_package.exists():
        raise RuntimeError(f"Missing text/audio package: {text_audio_package}")
    if not fusion55_package.exists():
        raise RuntimeError(f"Missing fusion55 package: {fusion55_package}")

    readme = """# Complete-232 Embedding Handoff

This handoff uses the same 232 samples for text, audio, and A/B/C/D task-combination fusion.

Files:
- `complete232_text_audio_embeddings.zip`: 232-sample text/audio raw encoder embeddings plus single-modality prediction outputs.
- `fusion55_task_embeddings.zip`: 55 downstream-fusion schemes, built from 11 task combinations x 5 method settings.
- `fold_split_5fold_seed42_complete_tasks_232.csv`: fixed fold assignment. For fold k, validation is `fold == k`; training is `fold != k`.
- `task_availability_complete_tasks_232.csv`: confirms all 232 rows have A/B/C/D audio.

The embeddings for fusion are raw frozen encoder embeddings before ProjectionRegressor.

Leakage rule: inside each fold, fit scaler, PCA/PLS/projection, feature selection, fusion model, and hyperparameters only on training rows. Then transform/predict the validation rows. Do not fit any supervised or distribution-estimating step on all 232 rows before cross-validation.
"""
    metadata = {
        "sample_subset": "complete A/B/C/D task subset",
        "n_samples": 232,
        "fold_rule": "fold == k is validation, fold != k is training",
        "fusion_schemes": "11 task combinations x 5 method settings = 55",
        "embedding_layer": "raw frozen encoder embedding before ProjectionRegressor",
    }
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(text_audio_package, "complete232_text_audio_embeddings.zip")
        zf.write(fusion55_package, "fusion55_task_embeddings.zip")
        add_if_exists(zf, fold_split_file, "fold_split_5fold_seed42_complete_tasks_232.csv")
        add_if_exists(zf, availability_file, "task_availability_complete_tasks_232.csv")
        zf.writestr("README.md", readme)
        zf.writestr("handoff_metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"[Complete232Delivery] wrote {out}")


if __name__ == "__main__":
    main()
