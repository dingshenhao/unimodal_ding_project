import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = ROOT / "only3"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma"}


def ffmpeg_available() -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return True
    except FileNotFoundError:
        return False


def check_audio_validity(filepath: Path) -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(filepath), "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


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


def inspect_folder(base_dir: Path) -> None:
    if not base_dir.exists():
        print(f"[error] Directory does not exist: {base_dir}")
        return
    if not base_dir.is_dir():
        print(f"[error] Path is not a directory: {base_dir}")
        return

    if not ffmpeg_available():
        print("[warning] ffmpeg was not found in PATH. Audio validity checks may fail.")

    total_subdirs = 0
    total_audio = 0
    total_invalid = 0

    for subdir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
        total_subdirs += 1
        print("=" * 90)
        print(f"[folder] {subdir.relative_to(base_dir)}")
        print("-" * 90)

        top_files = sorted(p for p in subdir.iterdir() if p.is_file())
        print("files:")
        if top_files:
            for filepath in top_files:
                print("  -", filepath.name)
        else:
            print("  <empty>")

        print("audio check:")
        audio_files = [
            p for p in subdir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        ]
        if not audio_files:
            print("  <no audio files>")
        else:
            for audio_file in sorted(audio_files):
                total_audio += 1
                ok = check_audio_validity(audio_file)
                rel_path = audio_file.relative_to(base_dir)
                if ok:
                    print(f"  [OK]     {rel_path}")
                else:
                    total_invalid += 1
                    print(f"  [BAD]    {rel_path}")

        print("result.txt:")
        result_txts = [
            p for p in subdir.rglob("*") if p.is_file() and p.name.lower() == "result.txt"
        ]
        if not result_txts:
            print("  <no result.txt>")
        else:
            for result_txt in sorted(result_txts):
                try:
                    print_txt_stream(result_txt)
                except Exception as exc:
                    print(f"[warning] Could not read {result_txt}: {exc}")
        print()

    print("=" * 90)
    print("Done.")
    print(f"  subfolders: {total_subdirs}")
    print(f"  audio files: {total_audio}")
    print(f"  invalid audio files: {total_invalid}")
    print("=" * 90)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Print result.txt and check audio files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Dataset root. Defaults to only3 under the project root.",
    )
    args = parser.parse_args()
    inspect_folder(args.root)


if __name__ == "__main__":
    main()
