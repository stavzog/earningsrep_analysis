"""Copy tuning/test results and final seed models into the committed results/ folder.

    python scripts/export_results.py

Copies outputs/model_tuning/ (Git-ignored) to results/model_tuning/, skipping
the duplicate best_model.pt and the per-epoch *_history.csv files (large, and
reproducible from the code), and replaces absolute local paths in JSON files
and checkpoints with "<local>" so no machine-specific paths are committed.
"""

import json
import re
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/model_tuning"
TARGET = ROOT / "results/model_tuning"
LOCAL_PATH = re.compile(r"(/Users/|/home/|[A-Za-z]:\\\\)\S*")


def scrub(value):
    if isinstance(value, str):
        return LOCAL_PATH.sub("<local>", value)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def main():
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
