import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT_FOLDER = ROOT / "excellent_data"


def required_files_for(folder_name: str) -> list[str]:
    return [
        f"{folder_name} 倒数.wav",
        f"{folder_name} 句重.wav",
        f"{folder_name} 图描.wav",
        f"{folder_name} 语流.wav",
        "result.txt",
    ]


def check_required_files(root_folder: Path) -> int:
    missing_folder_count = 0
    for folder_path in sorted(root_folder.iterdir()):
        if not folder_path.is_dir():
            continue

        missing_files = [
            filename
            for filename in required_files_for(folder_path.name)
            if not (folder_path / filename).is_file()
        ]
        if missing_files:
            missing_folder_count += 1
            print(f"{folder_path.name} missing files: {', '.join(missing_files)}")

    if missing_folder_count == 0:
        print("All folders contain the required files.")
    return missing_folder_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Check required dataset files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT_FOLDER,
        help="Dataset root. Defaults to excellent_data under the project root.",
    )
    args = parser.parse_args()

    if not args.root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {args.root}")
    check_required_files(args.root)


if __name__ == "__main__":
    main()
