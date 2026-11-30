"""Load empirical settings supplied with authorized inputs at run time."""

from functools import lru_cache
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def study():
    config = ROOT / "data" / "study_config.json"
    if not config.is_file():
        raise SystemExit("Empirical commands require a privately supplied study configuration. See INPUTS.md.")
    return json.loads(config.read_text(encoding="utf-8"))


def input_name(key):
    name = study()["files"][key]
    if not name or name in {".", ".."} or any(char in name for char in "/\\:"):
        raise ValueError(f"Expected a filename for {key} in the study configuration.")
    return name
