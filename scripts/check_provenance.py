"""Validate the per-file inventory against versioned JSON/JSONL and paper links."""
from fnmatch import fnmatchcase
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def inventory():
    doc = (ROOT/"docs/RESULTS_PROVENANCE.md").read_text()
    stages = (ROOT/"scripts/reproduce.sh").read_text()
    rules = re.findall(r"^\| `([^`]+)` \| `([^`]+)` \|", doc, re.M)
    for _, stage in rules:
        if stage != "reference" and not any(
                stage in line.strip().split(")", 1)[0].split("|") for line in stages.splitlines() if ")" in line):
            raise ValueError(f"unknown stage {stage}")
    files = subprocess.check_output(["git", "ls-files", "-z", "--", "*.json", "*.jsonl"],
                                    cwd=ROOT).decode().strip("\0").split("\0")
    used = set()
    for path in files:
        if not (ROOT/path).is_file():
            raise ValueError(f"missing tracked result: {path}")
        matches = [(pattern, stage) for pattern, stage in rules if fnmatchcase(path, pattern)]
        if len(matches) != 1:
            raise ValueError(f"{path}: expected one recipe, got {matches}")
        pattern, stage = matches[0]
        used.add(pattern)
        yield path, stage
    if used != {pattern for pattern, _ in rules}:
        raise ValueError(f"unused patterns: {set(p for p, _ in rules)-used}")


def main():
    rows = dict(inventory())
    doc = (ROOT/"docs/PAPER_MAP.md").read_text()
    for line in doc.splitlines():
        if line.startswith("|") and line.count("|") != 5:
            raise ValueError(line)
    for link in re.findall(r"\]\((\.\.?/[^)#]+)", doc):
        if not (ROOT/"docs"/link).exists():
            raise FileNotFoundError(link)
    for path, stage in rows.items():
        command = ("see reference instructions" if stage == "reference" else
                   "REBUILD=1 bash scripts/reproduce.sh " + stage)
        print(path, command, sep="\t")
    print(len(rows), "JSON/JSONL files accounted for")


if __name__ == "__main__":
    main()
