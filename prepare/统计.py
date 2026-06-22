import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLDER = ROOT / "dataset" / "wav_out"


def count_unique_people(path: Path) -> int:
    if not path.exists():
        print(f"Path does not exist: {path}")
        return 0

    names = set()
    for item in path.iterdir():
        name_part = item.name.split(" ")[0]
        if name_part:
            names.add(name_part)

    print("--- Summary ---")
    print(f"Unique people/items: {len(names)}")
    print("Names:")
    for index, name in enumerate(sorted(names), 1):
        print(f"{index}. {name}")
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Count unique names in a folder.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_FOLDER,
        help="Directory to inspect. Defaults to dataset/wav_out under the project root.",
    )
    args = parser.parse_args()
    count_unique_people(args.dir)


if __name__ == "__main__":
    main()
