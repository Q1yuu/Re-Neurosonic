"""Read-only checkpoint retention proposal. No deserialization or cleanup operation."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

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


def classify(path):
    """Conservative file-level inventory. No removal recommendation for unique research artifacts."""
    if path.name == "all_subjects_pairs.npz":
        return "pairing index", "V7, V8 and evaluation", "restore pinned data"
    if "datasets" in path.parts:
        return "dataset or provenance", "input and split verification", "restore pinned data"
    if path.name == "checkpoint-last.pth" or "neurosonic_cine" in path.parts:
        return "official release", "reference diagnostics", "restore pinned release"
    if "DNSMOS" in path.parts or "vggish" in str(path).lower():
        return "evaluation asset", "FAD or DNSMOS", "restore exact backend revision"
    if path.name == "latest.pt":
        return "resume anchor", "optimizer, EMA and RNG recovery", "no exact regeneration guarantee"
    if path.suffix in SUFFIXES and path.name not in OUTPUT_TENSORS:
        role = (
            "selected checkpoint"
            if path.stem.startswith(("best", "final"))
            else "historical checkpoint"
        )
        return role, "replay and experiment provenance", "no exact regeneration guarantee"
    if "__pycache__" in path.parts or ".ruff_cache" in path.parts or path.suffix == ".pyc":
        return "regenerable cache", "Python or lint tool", "yes, rerun matching tool"
    if any(part.startswith((".v8-", ".publishing-")) for part in path.parts):
        return "staging file", "check active writer and saved state", "unknown"
    if path.name in OUTPUT_TENSORS or path.name == "generated.f32":
        return (
            "generated or reference tensor",
            "evaluation evidence",
            "only with matching inputs and runtime",
        )
    if any(p in path.parts for p in ("outputs", "Results", "logs")):
        return "experiment record", "audit trail", "no"
    return "other retained file", "unclassified or source", "unknown"


def volume_inventory(root, includes=(), hash_duplicates=False):
    root = Path(root).resolve(strict=True)
    rows, groups, seen, warnings = [], defaultdict(list), set(), []
    usage = shutil.disk_usage(root)

    def files(area):
        if area.is_file():
            yield area
            return
        if not area.is_dir() or area.is_symlink():
            warnings.append(f"Missing or linked inventory root: {area}")
            return
        for location, dirs, names in os.walk(
            area, followlinks=False, onerror=lambda err: warnings.append(str(err))
        ):
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in {".ssh", ".git", ".aws", ".gnupg", ".config", ".kube"}
                and not (Path(location) / d).is_symlink()
            )
            for name in sorted(names):
                if not name.startswith(".env") and not name.endswith((".pem", ".key")):
                    yield Path(location) / name

    for area in (root, *includes):
        for path in files(Path(area).absolute()):
            if path in seen or path.is_symlink() or not path.is_file():
                continue
            seen.add(path)
            try:
                st = path.stat()
                purpose, depends, regenerate = classify(path)
                row = dict(
                    path=str(path),
                    bytes=st.st_size,
                    allocated_bytes=st.st_blocks * 512,
                    links=st.st_nlink,
                    device=st.st_dev,
                    inode=st.st_ino,
                    purpose=purpose,
                    dependencies=depends,
                    regeneration=regenerate,
                    action="KEEP" if purpose != "regenerable cache" else "REVIEW_CACHE",
                )
                rows.append(row)
                groups[st.st_size].append(row)
            except OSError as e:
                warnings.append(str(e))
    if hash_duplicates:
        for size, group in groups.items():
            if not size or len(group) < 2:
                continue
            keep = {}
            for row in sorted(group, key=lambda r: r["action"] != "KEEP"):
                try:
                    with Path(row["path"]).open("rb") as stream:
                        before = os.fstat(stream.fileno())
                        sha = hashlib.file_digest(stream, "sha256").hexdigest()
                        after = os.fstat(stream.fileno())
                    if before.st_mtime_ns != after.st_mtime_ns or after.st_size != size:
                        warnings.append("Changed during hashing: " + row["path"])
                        continue
                    row["sha256"] = sha
                    first = keep.setdefault(sha, row)
                    if row is not first:
                        row["identical_to"] = first["path"]
                        row["same_inode"] = (row["device"], row["inode"]) == (
                            first["device"],
                            first["inode"],
                        )
                except OSError as e:
                    warnings.append(str(e))
    return dict(
        root=str(root),
        capacity_bytes=usage.total,
        used_bytes=usage.used,
        free_bytes=usage.free,
        used_gib=usage.used / GIB,
        free_gib=usage.free / GIB,
        capacity_gib=usage.total / GIB,
        projected_v8_peak_gib=usage.used / GIB + 15,
        duplicate_hashing=hash_duplicates,
        deleted_files=0,
        warnings=warnings,
        files=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--volume", action="store_true", help="Full volume inventory including data and caches"
    )
    parser.add_argument(
        "--include",
        action="append",
        type=Path,
        default=[],
        help="Additional asset directory or file",
    )
    parser.add_argument(
        "--hash-duplicates",
        action="store_true",
        help="Stream SHA-256 only for equal-sized files. May read many GiB.",
    )
    args = parser.parse_args()
    report = (
        volume_inventory(args.root, args.include, args.hash_duplicates)
        if args.volume
        else inventory(args.root, args.hash_duplicates)
    )
    print(json.dumps(report, indent=2))
