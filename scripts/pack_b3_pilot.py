#!/usr/bin/env python3
"""Pack the source code and the pilot dataset for Colab, and write both hashes into the notebook.

The same files always give the same archives. The notebook holds the hashes, so it is not part of the source archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_b3_pilot_job import DATA_TAR_NAME, SPLITS  # noqa: E402
import pack_b2_src_tar  # noqa: E402
import yaml  # noqa: E402

CONFIG = "configs/gate_b3_pilot.yaml"
NOTEBOOK = "notebooks/gate_b3_pilot.ipynb"
SRC_TAR_NAME = "embodied_rl_src_b3_pilot.tar.gz"
SOURCE_PATHS = (
    *pack_b2_src_tar.INCLUDE_PATHS,
    "configs/gate_b3.yaml",
    CONFIG,
    "scripts/gate_b3.py",
    "scripts/gate_b3_train.py",
    "scripts/colab_b3_pilot_job.py",
    "scripts/pack_b3_pilot.py",
    "tests/test_b3_dataset.py",
    "tests/test_b3_policy.py",
    "tests/test_b3_colab_job.py",
)
TESTS = ("tests/test_b2_policy.py", "tests/test_b3_dataset.py", "tests/test_b3_policy.py", "tests/test_b3_colab_job.py")


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pack_dataset(dataset_dir: Path, expected_labels_sha256: dict[str, str], out_tar: Path) -> dict[str, object]:
    """Pack only the train and val splits. The blind test split stays out, even when it exists."""
    files = []
    for split in SPLITS:
        split_dir = dataset_dir / "splits" / split
        if sha256_file(split_dir / "labels.jsonl") != expected_labels_sha256[split]:
            raise ValueError(f"The labels of split '{split}' are not the registered ones.")
        files += [split_dir / "labels.jsonl", split_dir / "manifest.jsonl", *sorted((split_dir / "clips").glob("*.npz"))]
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w", format=tarfile.PAX_FORMAT) as tf:
        for path in files:
            info = tarfile.TarInfo(path.relative_to(dataset_dir).as_posix())  # No owner, time or permissions of this machine.
            info.size = path.stat().st_size
            with path.open("rb") as file:
                tf.addfile(info, file)
    return {
        "archive_path": str(out_tar),
        "size_bytes": out_tar.stat().st_size,
        "n_files": len(files),
        "sha256": sha256_file(out_tar),
    }


def write_hashes(notebook: Path, *, src_sha256: str, data_sha256: str) -> None:
    text = notebook.read_text(encoding="utf-8")
    for name, value in (("EXPECTED_SRC_TAR_SHA256", src_sha256), ("EXPECTED_DATA_TAR_SHA256", data_sha256)):
        text, count = re.subn(rf'{name} = \\"[^"\\]*\\"', f'{name} = \\\\"{value}\\\\"', text)
        if count != 1:
            raise ValueError(f"Expected one line '{name} = ...' in {notebook}, found {count}.")
    json.loads(text)
    notebook.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/packages"))
    ap.add_argument("--verify", action="store_true", help="also run the tests from the unpacked source archive")
    ap.add_argument("--extra-pythonpath", default="")
    args = ap.parse_args()

    run_cfg = yaml.safe_load((args.repo_root / CONFIG).read_text(encoding="utf-8"))
    dataset_hash = run_cfg["expected_dataset_hash"]
    src = pack_b2_src_tar.pack_b2_archive(args.repo_root, args.out_dir / SRC_TAR_NAME, include_paths=SOURCE_PATHS)
    if args.verify:
        result = pack_b2_src_tar.verify_archive_in_empty_tempdir(
            args.out_dir / SRC_TAR_NAME, extra_pythonpath=args.extra_pythonpath, tests=TESTS
        )
        print(result["stdout"], result["stderr"])
        if result["returncode"] != 0:
            return int(result["returncode"])
    data = pack_dataset(
        args.repo_root / "data/b3" / dataset_hash,
        run_cfg["expected_labels_sha256"],
        args.out_dir / "data_b3" / dataset_hash / DATA_TAR_NAME,
    )
    write_hashes(args.repo_root / NOTEBOOK, src_sha256=str(src["sha256"]), data_sha256=str(data["sha256"]))
    print(json.dumps({"source": src, "data": data}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
