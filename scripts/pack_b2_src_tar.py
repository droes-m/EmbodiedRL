#!/usr/bin/env python3
"""Deterministic Gate B2 source archive packager + clean-temp-dir verifier (Astra Audit §3).

Packages the current working tree (including untracked B2 files and `notebooks/gate_b2_pilot.ipynb`),
computes its exact SHA-256, and optionally verifies by extracting into an empty temporary directory
and running `pytest tests/test_b2_policy.py` from that isolated copy.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


# Note: `notebooks/gate_b2_pilot.ipynb` is the OUTER Colab launcher that pins the exact SHA-256
# of this archive in `EXPECTED_SRC_TAR_SHA256`, so it is intentionally excluded from the archive
# (avoiding a SHA-256 fixed-point paradox) and uploaded directly to Drive as the Colab notebook.
INCLUDE_PATHS: tuple[str, ...] = (
    "pyproject.toml",
    "RESEARCH.md",
    "configs/gate_b1.yaml",
    "configs/gate_b1_canonical_splits.json",
    "configs/gate_b2.yaml",
    "configs/gate_b2_2.yaml",
    "configs/gate_b2_2_scale.yaml",
    "docs/GATE_B2_IMPLEMENTATIEPLAN.md",
    "scripts/gate_b1.py",
    "scripts/gate_b2.py",
    "scripts/compare_b2_runs.py",
    "scripts/colab_b2_train_job.py",
    "scripts/benchmark_b2_throughput.py",
    "scripts/colab_b2_benchmark_job.py",
    "scripts/pack_b2_src_tar.py",
    "tests/test_b2_policy.py",
    "src/embodied_rl",
)

EXCLUDE_PARTS: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".DS_Store", ".git"})


def _should_exclude(path: Path) -> bool:
    return any(part in EXCLUDE_PARTS for part in path.parts) or path.suffix in (".pyc", ".pyo")


def pack_b2_archive(
    repo_root: Path, out_tar: Path, *, include_paths: tuple[str, ...] = INCLUDE_PATHS
) -> dict[str, object]:
    repo_root = repo_root.resolve()
    out_tar = out_tar.resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    files_to_add: list[Path] = []
    for rel in include_paths:
        p = repo_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Required Gate B2 archive path missing: {p}")
        if p.is_file():
            files_to_add.append(p)
        else:
            for sub in sorted(p.rglob("*")):
                if sub.is_file() and not _should_exclude(sub.relative_to(repo_root)):
                    files_to_add.append(sub)

    files_to_add = sorted(set(files_to_add), key=lambda x: str(x.relative_to(repo_root)))

    # Normalize BOTH tar member headers AND gzip header (filename="", mtime=0) for 100% byte-reproducible builds (P1)
    with out_tar.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for fp in files_to_add:
                    rel_s = str(fp.relative_to(repo_root))
                    info = tf.gettarinfo(str(fp), arcname=rel_s)
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    with fp.open("rb") as fobj:
                        tf.addfile(info, fobj)

    h = hashlib.sha256()
    with out_tar.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "archive_path": str(out_tar),
        "size_bytes": out_tar.stat().st_size,
        "n_files": len(files_to_add),
        "sha256": h.hexdigest(),
        "included_top_paths": list(include_paths),
    }


def verify_archive_in_empty_tempdir(
    out_tar: Path, *, extra_pythonpath: str = "", tests: tuple[str, ...] = ("tests/test_b2_policy.py",)
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="b2_tar_verify_") as tmp:
        tmp_p = Path(tmp)
        with tarfile.open(out_tar, "r:gz") as tf:
            try:
                tf.extractall(tmp_p, filter="data")
            except TypeError:
                tf.extractall(tmp_p)
        env = dict(os.environ)
        pp = str(tmp_p / "src")
        if extra_pythonpath:
            pp = f"{pp}:{extra_pythonpath}"
        env["PYTHONPATH"] = pp
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *tests],
            cwd=str(tmp_p),
            env=env,
            capture_output=True,
            text=True,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Package & verify Gate B2 source archive")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out", default="/tmp/embodied_rl_b2_src.tar.gz")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--extra-pythonpath", default="")
    args = ap.parse_args()

    meta = pack_b2_archive(Path(args.repo_root), Path(args.out))
    print(json.dumps(meta, indent=2))
    if args.verify:
        vres = verify_archive_in_empty_tempdir(Path(args.out), extra_pythonpath=args.extra_pythonpath)
        print(vres["stdout"])
        if vres["stderr"]:
            print(vres["stderr"], file=sys.stderr)
        return int(vres["returncode"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
