import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks"
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from benchmark_semantic_models import DEFAULT_AUDIO_ROOT, DEFAULT_DATA_JSON, load_entries  # noqa: E402
from fold_split_utils import fold_rows_for_entries, write_fold_split_for_entries  # noqa: E402
from task_subset_utils import filter_complete_task_entries, task_availability_rows, write_task_availability_csv  # noqa: E402


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def write_csv(path: Path, rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the fixed 5-fold split file for the complete A/B/C/D 232-sample subset.")
    parser.add_argument("--data-json", type=Path, default=DEFAULT_DATA_JSON)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--fold-split-file", type=Path, default=ROOT / "configs" / "fold_split_5fold_seed42.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "configs" / "fold_split_5fold_seed42_complete_tasks_232.csv")
    parser.add_argument("--availability-all-out", type=Path, default=ROOT / "configs" / "task_availability_all_330.csv")
    parser.add_argument("--availability-used-out", type=Path, default=ROOT / "configs" / "task_availability_complete_tasks_232.csv")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_json = resolve_path(args.data_json)
    audio_root = resolve_path(args.audio_root)
    fold_split_file = resolve_path(args.fold_split_file)
    out = resolve_path(args.out)
    availability_all_out = resolve_path(args.availability_all_out)
    availability_used_out = resolve_path(args.availability_used_out)

    entries = load_entries(data_json, audio_root, 0, args.seed)
    availability = task_availability_rows(entries)
    write_task_availability_csv(availability_all_out, availability)
    used_entries = filter_complete_task_entries(entries, availability)
    write_task_availability_csv(availability_used_out, task_availability_rows(used_entries))
    write_fold_split_for_entries(fold_split_file, used_entries, out)

    fold_rows = fold_rows_for_entries(out, used_entries)
    counts = Counter(str(row["fold"]) for row in fold_rows)
    print(f"[CompleteTaskSplit] loaded={len(entries)} complete={len(used_entries)}")
    print(f"[CompleteTaskSplit] wrote {out}")
    print("[CompleteTaskSplit] fold counts: " + ", ".join(f"{fold}={counts[fold]}" for fold in sorted(counts)))
    print(f"[CompleteTaskSplit] availability all: {availability_all_out}")
    print(f"[CompleteTaskSplit] availability used: {availability_used_out}")


if __name__ == "__main__":
    main()
