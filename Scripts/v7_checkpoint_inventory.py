"""Read-only checkpoint retention proposal. No deserialization or cleanup operation."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

GIB = 1024**3
SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors"}
NUMBERED = re.compile(r"(?:step|epoch|checkpoint)[_-](\d+)")
GENERATION = re.compile(r"generation_(?:raw_)?(\d+)")
OUTPUT_TENSORS = {"prediction.pt", "generated_audio.pt", "reference_audio.pt"}


def evidence(root, files):
    """Collect explicit checkpoint paths and step/epoch references conservatively."""
    references = defaultdict(set)
    epochs = set()
    steps = defaultdict(set)
    warnings = []

    def visit(value, source):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "checkpoint_epoch" and isinstance(item, int):
                    epochs.add(item)
                if key in {"history", "raw_history"} and isinstance(item, list):
                    for row in item:
                        if isinstance(row, dict) and isinstance(row.get("step"), int):
                            steps[source.parent].add(row["step"])
                visit(item, source)
        elif isinstance(value, list):
            for item in value:
                visit(item, source)
        elif isinstance(value, str) and value.endswith(tuple(SUFFIXES)):
            # Relative paths and absolute paths from another machine both occur.
            references[Path(value).name].add((value, str(source.relative_to(root))))

    for path in files:
        if path.suffix not in {".json", ".jsonl"}:
            continue
        match = GENERATION.fullmatch(path.stem)
        if match:
            steps[path.parent].add(int(match[1]))
        try:
            with path.open() as stream:
                if path.suffix == ".jsonl":
                    for line in stream:
                        if line.strip():
                            visit(json.loads(line), path)
                else:
                    visit(json.load(stream), path)
        except (ValueError, OSError) as exc:
            warnings.append(f"{path.relative_to(root)}: {exc}")
    return references, epochs, steps, warnings


def inventory(root, hash_duplicates=False):
    root = Path(root).resolve()
    files = sorted(
        f
        for area in ("checkpoints", "outputs", "Results")
        for f in (root / area).rglob("*")
        if f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(root)
    )
    references, epochs, steps, warnings = evidence(root, files)
    rows = []
    sizes = defaultdict(list)
    for f in files:
        if f.suffix not in SUFFIXES:
            continue
        rel = str(f.relative_to(root))
        stat = f.stat()
        sources = sorted(
            {
                source
                for name, source in references[f.name]
                if name == f.name or name.endswith(rel) or rel.endswith(name)
            }
        )
        number = NUMBERED.fullmatch(f.stem)
        if sources:
            reason = "evaluation or provenance reference"
        elif f.name in OUTPUT_TENSORS:
            reason = "saved prediction or reference tensor"
        elif f.stem.startswith(("best", "final", "latest", "checkpoint-last")):
            reason = "selected model, final export or recovery anchor"
        elif (
            number
            and f.stem.startswith("step")
            and "overfit_02" in f.parts
            and int(number[1]) in (100, 200)
        ):
            reason = "reported overfit_02 separation evaluation"
        elif number and f.stem.startswith("step") and int(number[1]) in steps[f.parent]:
            reason = "recorded generation evaluation at this step"
        elif number and f.stem.startswith("epoch") and int(number[1]) in epochs:
            reason = "recorded evaluation epoch, conservative cross-run match"
        elif number:
            reason = "numbered snapshot with no located evaluation reference"
        else:
            reason = "unclassified artifact"
        review = number and reason.startswith("numbered") and not warnings
        row = dict(
            path=rel,
            bytes=stat.st_size,
            links=stat.st_nlink,
            evidence=sources,
            status="REVIEW_INTERMEDIATE" if review else "KEEP",
            reason=reason,
        )
        rows.append(row)
        if f.name not in OUTPUT_TENSORS:
            sizes[stat.st_size].append(row)

    if hash_duplicates:
        for group in sizes.values():
            if len(group) < 2:
                continue
            keepers = {}
            for row in sorted(group, key=lambda r: r["status"] != "KEEP"):
                path = root / row["path"]
                with path.open("rb") as handle:
                    hasher = hashlib.sha256()
                    for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
                        hasher.update(chunk)
                digest = row["sha256"] = hasher.hexdigest()
                first = keepers.setdefault(digest, row)
                if first is not row:
                    row["identical_to"] = first["path"]
                    if first["status"] == "REVIEW_INTERMEDIATE":
                        first.update(status="KEEP", reason="retain one copy of identical bytes")
                    if row["status"] == "REVIEW_INTERMEDIATE" and row["links"] == 1:
                        row["status"] = "REVIEW_DUPLICATE"

    def size(status):
        return sum(r["bytes"] for r in rows if r["status"] == status and r["links"] == 1)

    return dict(
        root=str(root),
        proposal_only=True,
        deleted_files=0,
        duplicate_hashing=hash_duplicates,
        warnings=warnings,
        duplicate_logical_bytes=size("REVIEW_DUPLICATE"),
        unproven_intermediate_bytes=size("REVIEW_INTERMEDIATE"),
        duplicate_gib=size("REVIEW_DUPLICATE") / GIB,
        unproven_intermediate_gib=size("REVIEW_INTERMEDIATE") / GIB,
        files=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--hash-duplicates",
        action="store_true",
        help="Stream SHA-256 only for equal-sized files. May read many GiB.",
    )
    args = parser.parse_args()
    print(json.dumps(inventory(args.root, args.hash_duplicates), indent=2))
