"""Tiny reader/writer for dataset.yaml so data prep needs no PyYAML."""
import re
from pathlib import Path


def read_names(path: Path):
    names, inside = {}, False
    for line in Path(path).read_text().splitlines():
        if line.startswith("names:"): inside = True; continue
        if inside:
            m = re.match(r"\s+(\d+):\s*(.+?)\s*(#.*)?$", line)
            if m: names[int(m.group(1))] = m.group(2)
            elif line.strip() and not line.startswith(" "): break
    return names


def set_path(path: Path, value: str):
    t = Path(path).read_text()
    Path(path).write_text(re.sub(r"(?m)^path:.*$", f"path: {value}", t))
