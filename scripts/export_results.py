"""Copy tuning/test results and final seed models into the committed results/ folder.

    python scripts/export_results.py

Copies outputs/model_tuning/ (Git-ignored) to results/model_tuning/, skipping
the duplicate best_model.pt and the per-epoch *_history.csv files (large, and
reproducible from the code), and redacts local data/output directory metadata
and command arguments in JSON files and checkpoints.
"""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/model_tuning"
TARGET = ROOT / "results/model_tuning"
LOCAL_PATH_KEYS = {"data_dir", "output_dir"}
LOCAL_PATH_OPTIONS = {"--data-dir", "--output-dir"}


def scrub_command(arguments):
    """Redact complete values passed to path-valued command-line options."""
    scrubbed = []
    redact_next = False
    for argument in arguments:
        if redact_next:
            scrubbed.append("<local>")
            redact_next = False
        elif isinstance(argument, str) and argument in LOCAL_PATH_OPTIONS:
            scrubbed.append(argument)
            redact_next = True
        elif isinstance(argument, str) and any(
            argument.startswith(f"{option}=") for option in LOCAL_PATH_OPTIONS
        ):
            option = argument.split("=", 1)[0]
            scrubbed.append(f"{option}=<local>")
        else:
            scrubbed.append(scrub(argument))
    return scrubbed


def scrub(value, key=None):
    """Redact known path fields without relying on path separators or whitespace."""
    if isinstance(value, dict):
        return {
            k: (
                scrub_command(v)
                if k == "command" and isinstance(v, list)
                else scrub(v, key=k)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str) and key in LOCAL_PATH_KEYS:
        return "<local>"
    return value


def main():
    import torch

    if TARGET.exists():
        shutil.rmtree(TARGET)
    for path in sorted(SOURCE.rglob("*")):
        if path.is_dir() or path.name == "best_model.pt" or path.name.endswith("_history.csv"):
            continue
        target = TARGET / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            target.write_text(json.dumps(scrub(json.loads(path.read_text())), indent=2) + "\n")
        elif path.suffix == ".pt":
            checkpoint = torch.load(path, weights_only=False)
            checkpoint["provenance"] = scrub(checkpoint["provenance"])
            torch.save(checkpoint, target)
        else:
            shutil.copy2(path, target)
    print(f"Exported {sum(1 for p in TARGET.rglob('*') if p.is_file())} files to {TARGET}")


if __name__ == "__main__":
    main()
