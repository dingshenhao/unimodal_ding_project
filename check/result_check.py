import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = ROOT / "excellent_data"


def print_txt_stream(filepath: Path) -> None:
    encodings = ("utf-8", "utf-8-sig", "gb18030", "utf-16", "utf-16le", "utf-16be")
    for encoding in encodings:
        try:
            with filepath.open("r", encoding=encoding) as f:
                for line in f:
                    print(line.rstrip("\n"))
            return
        except UnicodeDecodeError:
            continue

    with filepath.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            print(line.rstrip("\n"))


def print_all_txt(base_dir: Path) -> None:
    if not base_dir.exists():
        print(f"[error] Directory does not exist: {base_dir}")
        return
    if not base_dir.is_dir():
        print(f"[error] Path is not a directory: {base_dir}")
        return

    for filepath in sorted(base_dir.rglob("*.txt")):
        rel_dir = filepath.parent.relative_to(base_dir) if filepath.parent != base_dir else Path(".")
        try:
            print(f"[folder] {rel_dir}")
            print_txt_stream(filepath)
        except Exception as exc:
            print("=" * 80)
            print(f"[folder] {rel_dir} | [file] {filepath.name}")
            print("-" * 80)
            print(f"[warning] Could not read {filepath}: {exc}")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Print all txt files under a dataset root.")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Dataset root. Defaults to excellent_data under the project root.",
    )
    args = parser.parse_args()
    print_all_txt(args.root)


if __name__ == "__main__":
    main()
