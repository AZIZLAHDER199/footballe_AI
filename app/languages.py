"""Reproducible source-byte inventory of any Git tree. Includes notebooks in full."""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path


LANGUAGES = {
    ".py": "Python", ".pyw": "Python", ".ipynb": "Jupyter Notebook",
    ".js": "JavaScript", ".cjs": "JavaScript", ".mjs": "JavaScript",
    ".html": "HTML", ".css": "CSS", ".cmd": "Batchfile", ".bat": "Batchfile",
    ".ps1": "PowerShell", ".ts": "TypeScript", ".jsx": "JSX", ".tsx": "TSX",
    ".sh": "Shell", ".vue": "Vue", ".scss": "SCSS", ".sql": "SQL",
}
DATA = {".md", ".ini", ".yaml", ".json", ".txt", ".pkl", ".jpg", ".png", ".svg"}


def inventory(revision="HEAD"):
    tree = subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{tree}"],
                                   text=True).strip()
    listing = subprocess.check_output(["git", "ls-tree", "-rlz", tree])
    sources, other = Counter(), Counter()
    for line in listing.split(b"\0"):
        if not line:
            continue
        meta, name = line.split(b"\t", 1)
        path = Path(name.decode("utf8"))
        size = int(meta.split()[-1])
        ext = path.suffix.lower()
        if ext in DATA or path.name == ".gitignore":
            other[ext or path.name] += size
        else:
            # Unknown extensions count against Python until classified.
            sources[LANGUAGES.get(ext, ext or path.name)] += size
    return dict(tree=tree, bytes=dict(sources.most_common()), source_bytes=sources.total(),
                python_pct=round(100 * sources["Python"] / sources.total(), 4),
                data_and_docs=dict(other.most_common()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", nargs="?", default="HEAD")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--minimum", type=float)
    options = parser.parse_args()
    result = inventory(options.revision)
    data = json.dumps(result, indent=2)
    if options.output:
        options.output.write_text(data + "\n", encoding="utf8")
    print(data)
    if options.minimum is not None and result["python_pct"] < options.minimum:
        raise SystemExit(1)
