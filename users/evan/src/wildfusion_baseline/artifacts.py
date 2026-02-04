import shutil
from pathlib import Path
from typing import Iterable, List


def copy_artifacts(artifacts_dir: str, paths: Iterable[str]) -> List[str]:
    target_dir = Path(artifacts_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    for path in paths:
        if not path:
            continue
        source = Path(path).expanduser()
        if not source.exists():
            continue
        destination = target_dir / source.name
        shutil.copy2(source, destination)
        copied.append(str(destination))
    return copied
