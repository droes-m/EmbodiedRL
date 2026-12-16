"""Persistent, zero-popup Google Drive sync helpers backed by `rclone`.

Replaces interactive `google.colab.drive.mount()` when a local gitignored
`.embodied_rclone.conf` is present, while preserving every Gate B1 P0.4
safety invariant:
- Drive owner guard SHA-256 check (`.drive_owner_guard.json`) before any access
- Generationed checkpoint uploads (`generations/gen_XXXX/`) with server-side
  hash verification before `latest_manifest.json` is written last
- Authoritative restore from `latest_manifest.json` -> `generations/gen_XXXX/`
  with full local SHA-256 verification (ignoring flat copies completely)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

RCLONE_PREFIX = "rclone:"
_RCLONE_LINUX_ZIP_URLS = (
    "https://github.com/rclone/rclone/releases/download/v1.69.1/rclone-v1.69.1-linux-amd64.zip",
    "https://downloads.rclone.org/rclone-current-linux-amd64.zip",
)

_SNAPSHOT_EXCLUDES = [
    "generations/**",
    "latest_manifest.json",
    "job_verification.json",
    "b1_train_reports.tar.gz",
    "b1_train_remote.log",
    "*.tmp",
    "*.sync_tmp",
    ".*.tmp",
    ".*.sync_tmp",
]


def is_rclone_uri(value: str | Path | None) -> bool:
    if value is None:
        return False
    return str(value).startswith(RCLONE_PREFIX)


def strip_rclone_prefix(uri: str | Path) -> str:
    s = str(uri)
    if s.startswith(RCLONE_PREFIX):
        return s[len(RCLONE_PREFIX) :]
    return s


def join_rclone_uri(base: str, *parts: str) -> str:
    """Join path segments onto an `rclone:remote:path` or `remote:path` URI."""
    has_prefix = base.startswith(RCLONE_PREFIX)
    raw = strip_rclone_prefix(base).rstrip("/")
    clean_parts = [str(p).strip("/") for p in parts if str(p).strip("/")]
    if clean_parts:
        joined = raw + ("/" if not raw.endswith(":") else "") + "/".join(clean_parts)
    else:
        joined = raw
    return (RCLONE_PREFIX + joined) if has_prefix else joined


def _file_hash(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_rclone_installed() -> str:
    """Return path to `rclone` binary, installing the official Linux static binary on Colab if missing."""
    override = os.environ.get("B1_RCLONE_BIN", "").strip()
    if override and Path(override).exists():
        return override
    found = shutil.which("rclone")
    if found:
        return found
    local_bin = Path("/tmp/rclone_bin/rclone")
    if local_bin.exists():
        return str(local_bin)

    t0 = time.perf_counter()
    local_bin.parent.mkdir(parents=True, exist_ok=True)
    zip_path = local_bin.parent / "rclone.zip"
    print("[rclone] Installing rclone binary on Colab VM...", flush=True)
    downloaded = False
    last_err = ""
    for url in _RCLONE_LINUX_ZIP_URLS:
        try:
            curl_bin = shutil.which("curl")
            if curl_bin:
                proc = subprocess.run(
                    [curl_bin, "-fsSL", "-A", "curl/8.5.0", "-o", str(zip_path), url],
                    check=False,
                    capture_output=True,
                    timeout=90.0,
                )
                if proc.returncode == 0 and zip_path.exists() and zip_path.stat().st_size > 1_000_000:
                    downloaded = True
                    break
                last_err = f"curl rc={proc.returncode} url={url} stderr={(proc.stderr or b'').decode('utf-8', errors='replace')[:200]}"
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
                with urllib.request.urlopen(req, timeout=90.0) as resp, zip_path.open("wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                if zip_path.exists() and zip_path.stat().st_size > 1_000_000:
                    downloaded = True
                    break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc} (url={url})"

    if downloaded:
        with zipfile.ZipFile(zip_path, "r") as zf:
            member = next((m for m in zf.namelist() if m.endswith("/rclone")), None)
            if member is None:
                raise RuntimeError("Downloaded rclone archive did not contain 'rclone' binary")
            with zf.open(member) as src, local_bin.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
        local_bin.chmod(0o755)
        print(f"[rclone] Installed {local_bin} in {time.perf_counter() - t0:.1f}s", flush=True)
        return str(local_bin)

    # Fallback 3: apt-get install rclone (Colab Ubuntu container)
    if shutil.which("apt-get"):
        subprocess.run(["apt-get", "update", "-qq"], check=False, timeout=90.0)
        proc = subprocess.run(["apt-get", "install", "-y", "-qq", "rclone"], check=False, timeout=120.0)
        found_apt = shutil.which("rclone")
        if proc.returncode == 0 and found_apt:
            print(f"[rclone] Installed {found_apt} via apt-get in {time.perf_counter() - t0:.1f}s", flush=True)
            return found_apt

    raise RuntimeError(f"Failed to install rclone on Colab VM ({last_err})")


def _resolve_config_path(config_path: str | Path | None = None) -> str | None:
    if config_path is not None and str(config_path).strip():
        return str(config_path)
    for env_key in ("B1_RCLONE_CONF", "RCLONE_CONFIG"):
        v = os.environ.get(env_key, "").strip()
        if v:
            return v
    return None


def _run_rclone(
    args: list[str],
    *,
    config_path: str | Path | None = None,
    timeout_s: float = 600.0,
    check: bool = True,
    capture_output: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    rclone_bin = ensure_rclone_installed()
    cmd = [rclone_bin]
    cfg_p = _resolve_config_path(config_path)
    if cfg_p:
        cmd += ["--config", cfg_p]
    cmd += args
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=capture_output,
        timeout=timeout_s,
    )
    if check and proc.returncode != 0:
        stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"rclone failed (rc={proc.returncode}): {' '.join(args)} | {stderr_txt[:600]}")
    return proc


def _rclone_lsf(
    remote_dir: str,
    *,
    dirs_only: bool = False,
    files_only: bool = False,
    config_path: str | Path | None = None,
) -> list[str]:
    args = ["lsf", strip_rclone_prefix(remote_dir)]
    if dirs_only:
        args.append("--dirs-only")
    if files_only:
        args.append("--files-only")
    proc = _run_rclone(args, config_path=config_path, check=False, timeout_s=120.0)
    if proc.returncode != 0:
        return []
    lines = [ln.strip().rstrip("/") for ln in proc.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    return lines


def _rclone_hashsum_map(
    remote_target: str,
    *,
    algo: str = "sha256",
    config_path: str | Path | None = None,
) -> dict[str, str]:
    """Return `{relpath: lowercase_hex}` from `rclone hashsum <algo>`."""
    proc = _run_rclone(
        ["hashsum", algo, strip_rclone_prefix(remote_target)],
        config_path=config_path,
        check=False,
        timeout_s=180.0,
    )
    if proc.returncode != 0:
        return {}
    out: dict[str, str] = {}
    for ln in proc.stdout.decode("utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        # Format: "<hash>  <relpath>" (hash can be empty/spaces if unsupported)
        parts = ln.split(None, 1)
        if len(parts) != 2:
            continue
        digest, rel = parts[0].strip().lower(), parts[1].strip().lstrip("./")
        if digest and all(c in "0123456789abcdef" for c in digest):
            out[rel] = digest
    return out


def verify_rclone_drive_owner_guard(
    remote_root: str,
    expected_sha256: str,
    *,
    config_path: str | Path | None = None,
) -> str:
    """Verify `.drive_owner_guard.json` on Drive via rclone matches the expected SHA-256."""
    expected = expected_sha256.strip().lower()
    if not expected:
        return ""
    guard_uri = join_rclone_uri(remote_root, ".drive_owner_guard.json")
    proc = _run_rclone(
        ["cat", strip_rclone_prefix(guard_uri)],
        config_path=config_path,
        check=False,
        timeout_s=60.0,
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"[Account Guard] Missing Google Drive owner marker via rclone: {guard_uri} ({stderr_txt[:200]}). "
            "Refusing to access Google Drive — check that .embodied_rclone.conf is authenticated with your personal account."
        )
    try:
        guard_data = json.loads(proc.stdout.decode("utf-8"))
        actual = str(guard_data.get("owner_sha256", "")).strip().lower()
    except Exception as exc:
        raise RuntimeError(f"[Account Guard] Invalid JSON in {guard_uri}: {exc}") from exc
    if actual != expected:
        raise RuntimeError(
            f"[Account Guard] WRONG GOOGLE DRIVE ACCOUNT! owner_sha256 mismatch at {guard_uri} "
            f"(got {actual[:12]}..., expected {expected[:12]}...). Refusing to continue."
        )
    print(f"[Account Guard] Verified Google Drive owner marker via rclone: {strip_rclone_prefix(guard_uri)}", flush=True)
    return actual


def restore_dataset_from_rclone(
    remote_ds_root: str,
    local_ds_dir: Path,
    split_mode_plan: list[tuple[str, list[str]]],
    *,
    config_path: str | Path | None = None,
) -> None:
    """Fast tar-backed + mode-selective Drive->Local dataset restore using rclone."""
    t_all = time.perf_counter()
    local_ds_dir.mkdir(parents=True, exist_ok=True)
    remote_entries = set(_rclone_lsf(remote_ds_root, config_path=config_path))

    splits_root = local_ds_dir / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)
    for sp, _ in split_mode_plan:
        local_sp = splits_root / sp
        if (local_sp / "labels.jsonl").exists():
            continue
        tar_name = f"splits_{sp}.tar"
        if tar_name in remote_entries:
            t0 = time.perf_counter()
            with tempfile.NamedTemporaryFile(prefix=f"rclone_{sp}_", suffix=".tar", delete=False) as tf_tmp:
                tmp_tar = Path(tf_tmp.name)
            try:
                _run_rclone(
                    ["copyto", strip_rclone_prefix(join_rclone_uri(remote_ds_root, tar_name)), str(tmp_tar)],
                    config_path=config_path,
                    timeout_s=300.0,
                )
                with tarfile.open(tmp_tar, "r") as tf:
                    tf.extractall(splits_root)
            finally:
                tmp_tar.unlink(missing_ok=True)
            print(
                f"[remote-b1-w3/rclone] Restored split '{sp}' from {tar_name} in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        else:
            t0 = time.perf_counter()
            sp_remote = join_rclone_uri(remote_ds_root, "splits", sp)
            sp_check = _rclone_lsf(sp_remote, config_path=config_path)
            if sp_check:
                local_sp.mkdir(parents=True, exist_ok=True)
                _run_rclone(
                    ["copy", strip_rclone_prefix(sp_remote), str(local_sp), "--transfers", "8", "--checkers", "8"],
                    config_path=config_path,
                    timeout_s=600.0,
                )
                print(
                    f"[remote-b1-w3/rclone] Restored split '{sp}' directory in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    remote_feat_root = join_rclone_uri(remote_ds_root, "features")
    feat_dirs = _rclone_lsf(remote_feat_root, dirs_only=True, config_path=config_path)
    if feat_dirs:
        local_feat_root = local_ds_dir / "features"
        local_feat_root.mkdir(parents=True, exist_ok=True)
        needed_prefixes = [f"{sp}_{mode}_" for sp, modes in split_mode_plan for mode in modes]
        for fname in sorted(feat_dirs):
            if any(fname.startswith(pref) for pref in needed_prefixes):
                t0 = time.perf_counter()
                dst_f = local_feat_root / fname
                dst_f.mkdir(parents=True, exist_ok=True)
                _run_rclone(
                    [
                        "copy",
                        strip_rclone_prefix(join_rclone_uri(remote_feat_root, fname)),
                        str(dst_f),
                        "--transfers",
                        "8",
                        "--checkers",
                        "8",
                    ],
                    config_path=config_path,
                    timeout_s=600.0,
                )
                print(
                    f"[remote-b1-w3/rclone] Restored features/{fname} in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    print(f"[remote-b1-w3/rclone] Total dataset restore finished in {time.perf_counter() - t_all:.1f}s", flush=True)


def pack_split_tar_to_rclone(
    local_split_dir: Path,
    remote_tar_uri: str,
    *,
    config_path: str | Path | None = None,
) -> None:
    if not local_split_dir.exists():
        return
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(prefix="rclone_pack_", suffix=".tar", delete=False) as tf_tmp:
        tmp_tar = Path(tf_tmp.name)
    try:
        with tarfile.open(tmp_tar, "w") as tf:
            tf.add(local_split_dir, arcname=local_split_dir.name)
        _run_rclone(
            ["copyto", str(tmp_tar), strip_rclone_prefix(remote_tar_uri)],
            config_path=config_path,
            timeout_s=300.0,
        )
    finally:
        tmp_tar.unlink(missing_ok=True)
    print(
        f"[remote-b1-w3/rclone] Uploaded split archive {strip_rclone_prefix(remote_tar_uri)} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def _required_checkpoint_relpaths(src_dir: Path, variant: str) -> list[str]:
    req: list[str] = [
        "ckpt_latest/projector.pt",
        "ckpt_latest/trainer_state.pt",
        "ckpt_latest/audit.json",
    ]
    if variant == "b1.2":
        lora_dir = src_dir / "ckpt_latest" / "lora_adapter"
        if lora_dir.exists():
            for p in sorted(lora_dir.rglob("*")):
                if p.is_file():
                    req.append(str(p.relative_to(src_dir).as_posix()))
    best_proj = src_dir / "ckpt_best" / "projector.pt"
    if best_proj.exists():
        req.append("ckpt_best/projector.pt")
        if (src_dir / "ckpt_best" / "trainer_state.pt").exists():
            req.append("ckpt_best/trainer_state.pt")
        if (src_dir / "ckpt_best" / "audit.json").exists():
            req.append("ckpt_best/audit.json")
        if variant == "b1.2":
            best_lora = src_dir / "ckpt_best" / "lora_adapter"
            if best_lora.exists():
                for p in sorted(best_lora.rglob("*")):
                    if p.is_file():
                        req.append(str(p.relative_to(src_dir).as_posix()))
    return req


def sync_checkpoint_generation_to_rclone(
    src_dir: Path,
    remote_run_dir: str,
    *,
    variant: str = "b1.1",
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Upload a generationed, hash-verified checkpoint snapshot to Google Drive via rclone."""
    if not src_dir.exists():
        raise FileNotFoundError(f"Cannot sync missing local run directory: {src_dir}")

    req_rels = _required_checkpoint_relpaths(src_dir, variant)
    local_sha256: dict[str, str] = {}
    local_md5: dict[str, str] = {}
    missing_local = []
    for rel in req_rels:
        p = src_dir / rel
        if not p.exists():
            missing_local.append(rel)
            continue
        local_sha256[rel] = _file_hash(p, "sha256")
        local_md5[rel] = _file_hash(p, "md5")
    if missing_local:
        raise RuntimeError(f"Cannot sync incomplete checkpoint to rclone; missing local files: {missing_local}")

    gens_remote = join_rclone_uri(remote_run_dir, "generations")
    existing = sorted(
        name for name in _rclone_lsf(gens_remote, dirs_only=True, config_path=config_path) if name.startswith("gen_")
    )
    next_idx = (int(existing[-1].split("_")[1]) + 1) if existing else 1
    gen_name = f"gen_{next_idx:04d}"
    gen_remote = join_rclone_uri(gens_remote, gen_name)

    exclude_args: list[str] = []
    for pat in _SNAPSHOT_EXCLUDES:
        exclude_args += ["--exclude", pat]

    # 1. Upload immutable generation directory
    _run_rclone(
        ["copy", str(src_dir), strip_rclone_prefix(gen_remote), "--transfers", "8", "--checkers", "8", *exclude_args],
        config_path=config_path,
        timeout_s=600.0,
    )

    # 2. Server-side hash verification of required checkpoint files inside the generation
    remote_sha256 = _rclone_hashsum_map(gen_remote, algo="sha256", config_path=config_path)
    errors: list[str] = []
    if all(rel in remote_sha256 for rel in req_rels):
        for rel in req_rels:
            if remote_sha256[rel] != local_sha256[rel]:
                errors.append(
                    f"Remote SHA-256 mismatch for {rel} (local={local_sha256[rel][:12]}, remote={remote_sha256[rel][:12]})"
                )
    else:
        remote_md5 = _rclone_hashsum_map(gen_remote, algo="md5", config_path=config_path)
        for rel in req_rels:
            if rel not in remote_md5:
                errors.append(f"Missing verified remote hash for {rel} in {strip_rclone_prefix(gen_remote)}")
            elif remote_md5[rel] != local_md5[rel]:
                errors.append(
                    f"Remote MD5 mismatch for {rel} (local={local_md5[rel][:12]}, remote={remote_md5[rel][:12]})"
                )
    if errors:
        raise RuntimeError(f"rclone checkpoint generation verification FAILED for {gen_name}: {errors}")

    # 3. Mirror flat files (for human inspection; authoritative restore NEVER trusts flat files!)
    _run_rclone(
        [
            "copy",
            str(src_dir),
            strip_rclone_prefix(remote_run_dir),
            "--transfers",
            "8",
            "--checkers",
            "8",
            *exclude_args,
        ],
        config_path=config_path,
        timeout_s=600.0,
    )

    # 4. Publish authoritative latest_manifest.json LAST
    manifest_obj = {
        "generation": gen_name,
        "generation_relpath": f"generations/{gen_name}",
        "variant": variant,
        "verified": True,
        "verified_files": local_sha256,
        "timestamp": round(time.time(), 2),
    }
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as tf:
        json.dump(manifest_obj, tf, indent=2)
        tf.write("\n")
        tmp_man = Path(tf.name)
    try:
        _run_rclone(
            ["copyto", str(tmp_man), strip_rclone_prefix(join_rclone_uri(remote_run_dir, "latest_manifest.json"))],
            config_path=config_path,
            timeout_s=120.0,
        )
    finally:
        tmp_man.unlink(missing_ok=True)
    return manifest_obj


def restore_verified_generation_from_rclone(
    remote_run_dir: str,
    local_run_dir: Path,
    *,
    variant: str | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Restore ONLY the latest SHA-256-verified generation named in `latest_manifest.json` via rclone."""
    man_uri = join_rclone_uri(remote_run_dir, "latest_manifest.json")
    proc = _run_rclone(["cat", strip_rclone_prefix(man_uri)], config_path=config_path, check=False, timeout_s=120.0)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    man = json.loads(proc.stdout.decode("utf-8"))
    if not man.get("verified"):
        raise RuntimeError(f"Refusing to restore unverified rclone Drive manifest: {man_uri}")
    gen_name = str(man.get("generation") or "")
    if not gen_name:
        raise RuntimeError(f"Drive manifest missing 'generation': {man_uri}")
    if variant is not None and man.get("variant") and str(man["variant"]) != variant:
        raise RuntimeError(f"Drive manifest variant mismatch: manifest={man['variant']} != expected={variant}")

    verified_files = dict(man.get("verified_files") or {})
    if not verified_files:
        raise RuntimeError(f"Drive manifest has empty verified_files: {man_uri}")

    gen_remote = join_rclone_uri(remote_run_dir, "generations", gen_name)
    with tempfile.TemporaryDirectory(prefix="rclone_restore_") as td:
        stage_dir = Path(td)
        _run_rclone(
            ["copy", strip_rclone_prefix(gen_remote), str(stage_dir), "--transfers", "8", "--checkers", "8"],
            config_path=config_path,
            timeout_s=600.0,
        )
        for rel, exp_sha in verified_files.items():
            p = stage_dir / rel
            if not p.exists():
                raise FileNotFoundError(f"Verified rclone generation missing file {rel} in {gen_remote}")
            got_sha = _file_hash(p, "sha256")
            if got_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 corruption detected in rclone Drive generation {gen_remote}/{rel}: "
                    f"got {got_sha[:12]}, expected {exp_sha[:12]}"
                )

        local_run_dir.mkdir(parents=True, exist_ok=True)
        for item in stage_dir.rglob("*"):
            if item.is_dir():
                continue
            rel = item.relative_to(stage_dir)
            dst = local_run_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.parent / f".{dst.name}.sync_tmp"
            shutil.copy2(item, tmp)
            tmp.replace(dst)

    for rel, exp_sha in verified_files.items():
        if _file_hash(local_run_dir / rel, "sha256") != exp_sha:
            raise RuntimeError(f"Restored local file {local_run_dir / rel} failed SHA-256 verification!")
    return man


def upload_file_and_verify_rclone(
    local_file: Path,
    remote_file: str,
    *,
    config_path: str | Path | None = None,
) -> tuple[bool, str]:
    """Upload a single file via `rclone copyto` and verify its remote hash matches local."""
    if not local_file.exists():
        return False, f"Local file missing: {local_file}"
    exp_sha = _file_hash(local_file, "sha256")
    exp_md5 = _file_hash(local_file, "md5")
    _run_rclone(
        ["copyto", str(local_file), strip_rclone_prefix(remote_file)],
        config_path=config_path,
        timeout_s=300.0,
    )
    r_sha = _rclone_hashsum_map(remote_file, algo="sha256", config_path=config_path)
    if r_sha:
        got = next(iter(r_sha.values()))
        if got != exp_sha:
            return False, f"Remote SHA-256 mismatch for {remote_file}: {got[:12]} != {exp_sha[:12]}"
        return True, exp_sha
    r_md5 = _rclone_hashsum_map(remote_file, algo="md5", config_path=config_path)
    if r_md5:
        got = next(iter(r_md5.values()))
        if got != exp_md5:
            return False, f"Remote MD5 mismatch for {remote_file}: {got[:12]} != {exp_md5[:12]}"
        return True, exp_sha
    return False, f"Could not verify remote hash for {remote_file}"


def sync_tree_to_rclone(
    local_dir: Path,
    remote_dir: str,
    *,
    config_path: str | Path | None = None,
) -> None:
    if not local_dir.exists():
        return
    exclude_args: list[str] = []
    for pat in _SNAPSHOT_EXCLUDES:
        exclude_args += ["--exclude", pat]
    _run_rclone(
        ["copy", str(local_dir), strip_rclone_prefix(remote_dir), "--transfers", "8", "--checkers", "8", *exclude_args],
        config_path=config_path,
        timeout_s=600.0,
    )
