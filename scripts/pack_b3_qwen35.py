#!/usr/bin/env python3
"""Pack the source code for Gate B3.3 or its diagnosis and write its hash into the notebook. The dataset archive is the
one of the pilot. Each has its own archive, so a new one never breaks the notebook of the other."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pack_b2_src_tar  # noqa: E402
from pack_b3_pilot import SOURCE_PATHS, sha256_file, write_hashes  # noqa: E402

TARGETS = {  # target: (notebook, source archive)
    "b3_3": ("notebooks/gate_b3_qwen35.ipynb", "embodied_rl_src_b3_qwen35.tar.gz"),
    "diagnose": ("notebooks/gate_b3_qwen35_diagnose.ipynb", "embodied_rl_src_b3_qwen35_diagnose.tar.gz"),
    "b3_3_v2": ("notebooks/gate_b3_qwen35_v2.ipynb", "embodied_rl_src_b3_qwen35_v2.tar.gz"),
    "kernels": ("notebooks/gate_b3_qwen35_kernels.ipynb", "embodied_rl_src_b3_qwen35_kernels.tar.gz"),
    "b3_4_start": ("notebooks/gate_b3_4_start.ipynb", "embodied_rl_src_b3_4_start.tar.gz"),
    "b3_3b": ("notebooks/gate_b3_3b.ipynb", "embodied_rl_src_b3_3b.tar.gz"),
    "b3_4_diagnose": ("notebooks/gate_b3_4_diagnose.ipynb", "embodied_rl_src_b3_4_diagnose.tar.gz"),
    "b3_4_overfit": ("notebooks/gate_b3_4_overfit.ipynb", "embodied_rl_src_b3_4_overfit.tar.gz"),
    "b3_4_pilot": ("notebooks/gate_b3_4_pilot.ipynb", "embodied_rl_src_b3_4_pilot.tar.gz"),
    "b3_4_extract": ("notebooks/gate_b3_4_extract.ipynb", "embodied_rl_src_b3_4_extract.tar.gz"),
}
NEW_PATHS = (
    "configs/gate_b3_qwen35.yaml",
    "configs/gate_b3_qwen35_diagnose.yaml",
    "configs/gate_b3_qwen35_v2.yaml",
    "configs/gate_b3_qwen35_kernels.yaml",
    "configs/gate_b3_4_start.yaml",
    "configs/gate_b3_3b.yaml",
    "configs/gate_b3_4_diagnose.yaml",
    "configs/gate_b3_4_overfit.yaml",
    "configs/gate_b3_4_pilot.yaml",
    "configs/gate_b3_4_extract.yaml",
    "configs/b3_qwen35_reference.json",
    "scripts/gate_b3_qwen35.py",
    "scripts/diagnose_b3_qwen35.py",
    "scripts/kernels_b3_qwen35.py",
    "scripts/b3_4_kernels.py",
    "scripts/b3_4_overfit.py",
    "scripts/b3_4_diagnose.py",
    "scripts/b3_4_pilot.py",
    "scripts/b3_4_extract.py",
    "scripts/analyze_b3_3b.py",
    "scripts/colab_b3_qwen35_job.py",
    "scripts/pack_b3_qwen35.py",
    "tests/test_b3_qwen35.py",
    "tests/test_b3_4.py",
    "tests/test_b3_4_pilot.py",
    "tests/test_b3_4_extract.py",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/b3/packages"))
    ap.add_argument("--data-tar", type=Path, default=Path("runs/b3/packages/data_b3/d69d94dc2556/splits_train_val.tar"))
    ap.add_argument("--extra-pythonpath", default="")
    ap.add_argument("--target", choices=TARGETS, default="b3_3")
    args = ap.parse_args()
    notebook, src_tar_name = TARGETS[args.target]
    out_tar = args.out_dir / src_tar_name
    src = pack_b2_src_tar.pack_b2_archive(args.repo_root, out_tar, include_paths=(*SOURCE_PATHS, *NEW_PATHS))
    result = pack_b2_src_tar.verify_archive_in_empty_tempdir(
        out_tar,
        extra_pythonpath=args.extra_pythonpath,
        tests=("tests/test_b3_qwen35.py", "tests/test_b3_4.py", "tests/test_b3_4_pilot.py", "tests/test_b3_4_extract.py"),
    )
    print(result["stdout"], result["stderr"])
    if result["returncode"] != 0:
        return int(result["returncode"])
    write_hashes(args.repo_root / notebook, src_sha256=str(src["sha256"]), data_sha256=sha256_file(args.data_tar))
    print(json.dumps({key: src[key] for key in ("archive_path", "size_bytes", "n_files", "sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
