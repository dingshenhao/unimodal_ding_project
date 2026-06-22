import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_DIR = ROOT / "dataset" / "merged_audio"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma"}


def check_audio_validity(filepath: Path) -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(filepath), "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return result.returncode == 0
    except Exception as exc:
        print(f"Exception while checking {filepath}: {exc}")
        return False


def check_audio_files_in_directory(directory: Path) -> int:
    invalid_files = []
    for filepath in sorted(directory.rglob("*")):
        if filepath.is_file() and filepath.suffix.lower() in AUDIO_EXTS:
            if not check_audio_validity(filepath):
                invalid_files.append(filepath)

    if invalid_files:
        print("\nInvalid audio files:")
        for invalid_file in invalid_files:
            print(invalid_file)
    else:
        print("\nAll audio files are valid.")

    return len(invalid_files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check audio files with ffmpeg.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_AUDIO_DIR,
        help="Directory to scan. Defaults to dataset/merged_audio under the project root.",
    )
    args = parser.parse_args()

    if not args.dir.exists():
        raise FileNotFoundError(f"Audio directory does not exist: {args.dir}")
    check_audio_files_in_directory(args.dir)


if __name__ == "__main__":
    main()
