import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


DEFAULT_ARGS = [
    "--hours",
    "7",
    "--device",
    "cuda",
    "--dtype",
    "float16",
    "--sample-size",
    "80",
    "--full-sample-size",
    "0",
    "--top-n-full",
    "2",
    "--text-batch-size",
    "1",
    "--max-audio-seconds",
    "20",
    "--reserve-full-minutes",
    "90",
    "--extra-large-timeout-minutes",
    "75",
]


def main() -> None:
    from benchmarks.run_final_selection import main as run_final_selection

    if len(sys.argv) == 1:
        sys.argv = [sys.argv[0], *DEFAULT_ARGS]
    run_final_selection()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        out_dir = ROOT / "benchmarks" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        crash_log = out_dir / "RUN_FINAL_SELECTION_BALANCED_crash.log"
        crash_log.write_text(
            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            encoding="utf-8",
        )
        print(f"[RUN_FINAL_SELECTION_BALANCED] launcher crashed. See: {crash_log}")
        raise
