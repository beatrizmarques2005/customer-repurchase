"""Persistent joblib cache for the pipeline steps before the model."""
import hashlib
import shutil
from pathlib import Path

from joblib import Memory


def _code_version() -> str:
    """Short hash of every ``src/*.py`` file: it changes when any of them is edited."""
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.rglob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()[:12]


# Read once, when the program starts: files saved later are not the code that is running.
CODE_VERSION = _code_version()


def open_cache(config: dict, root: Path) -> Memory | None:
    """Open the cache in ``<cache.dir>/code_<version>``, or return ``None`` when ``cache.enabled`` is off.

    joblib does not notice edits to our transformers and would return results of the old code, so each
    version of ``src`` gets its own folder. Folders of other versions are deleted.
    """
    spec = config.get("cache") or {}
    if not spec.get("enabled", False):
        return None
    current = root / spec["dir"] / f"code_{CODE_VERSION}"
    for folder in current.parent.glob("code_*"):
        if folder != current:
            shutil.rmtree(folder, ignore_errors=True)
    return Memory(current, verbose=0)
