"""Zero-dependency pure-Python Linux seccomp-bpf sandbox for Colab / container environments.

Google Colab containers run without CAP_SYS_ADMIN, so bubblewrap/unshare/nested Docker fail.
This module installs a kernel-enforced seccomp-bpf syscall denylist via ctypes right after
worker.py finishes importing numpy and setting up stdin/stdout IPC, blocking:
  - Network syscalls (socket, connect, bind, listen, accept, sendto, recvfrom, socketpair)
  - Process spawning / control (fork, vfork, clone, clone3, execve, execveat, kill, ptrace)
  - Filesystem access / mutation (open, openat, openat2, creat, unlink, rename, mkdir, chmod, ...)

Pure-Python computation, NumPy/BLAS ops, memory allocation (brk/mmap), and stdin/stdout IPC
continue running at full native speed.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import resource
import struct
import sys


# Linux prctl & seccomp constants
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

# BPF opcodes
BPF_LD = 0x00
BPF_W = 0x00
BPF_ABS = 0x20
BPF_JMP = 0x05
BPF_JEQ = 0x10
BPF_K = 0x00
BPF_RET = 0x06

SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_KILL_PROCESS = 0x80000000

# seccomp_data struct offsets: nr=0 (u32), arch=4 (u32)
_OFFSET_NR = 0
_OFFSET_ARCH = 4

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7

# Linux syscall numbers by architecture (verified against Linux UAPI headers)
_DENIED_SYSCALLS_X86_64: dict[str, int] = {
    # Filesystem open / mutate
    "open": 2,
    "openat": 257,
    "openat2": 437,
    "creat": 85,
    "unlink": 87,
    "unlinkat": 263,
    "rename": 82,
    "renameat": 264,
    "renameat2": 316,
    "mkdir": 83,
    "mkdirat": 258,
    "rmdir": 84,
    "chmod": 90,
    "fchmod": 91,
    "chown": 92,
    "link": 86,
    "linkat": 265,
    "symlink": 88,
    "symlinkat": 266,
    "truncate": 76,
    "mount": 165,
    "chroot": 161,
    "pivot_root": 155,
    # Network
    "socket": 41,
    "connect": 42,
    "accept": 43,
    "sendto": 44,
    "recvfrom": 45,
    "bind": 49,
    "listen": 50,
    "socketpair": 53,
    "accept4": 288,
    # Process spawning / signals / tracing
    "clone": 56,
    "fork": 57,
    "vfork": 58,
    "execve": 59,
    "kill": 62,
    "ptrace": 101,
    "tkill": 200,
    "tgkill": 234,
    "execveat": 322,
    "clone3": 435,
}

_DENIED_SYSCALLS_AARCH64: dict[str, int] = {
    # Filesystem open / mutate (generic Linux asm-generic/unistd.h)
    "openat": 56,
    "openat2": 437,
    "unlinkat": 35,
    "renameat": 38,
    "renameat2": 276,
    "mkdirat": 34,
    "fchmod": 52,
    "fchmodat": 53,
    "linkat": 37,
    "symlinkat": 36,
    "truncate": 45,
    "mount": 40,
    "chroot": 51,
    "pivot_root": 41,
    # Network
    "socket": 198,
    "socketpair": 199,
    "bind": 200,
    "listen": 201,
    "accept": 202,
    "connect": 203,
    "sendto": 206,
    "recvfrom": 207,
    "accept4": 242,
    # Process spawning / signals / tracing
    "ptrace": 117,
    "kill": 129,
    "tkill": 130,
    "tgkill": 131,
    "clone": 220,
    "execve": 221,
    "execveat": 281,
    "clone3": 435,
}


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_uint16),
        ("filter", ctypes.POINTER(_SockFilter)),
    ]


def _stmt(code: int, k: int) -> tuple[int, int, int, int]:
    return (code, 0, 0, k)


def _jump(code: int, k: int, jt: int, jf: int) -> tuple[int, int, int, int]:
    return (code, jt, jf, k)


def build_seccomp_bpf_program(machine: str | None = None) -> list[tuple[int, int, int, int]]:
    """Build a portable seccomp-bpf instruction list denying network, fork/exec, and file access."""
    arch_name = (machine or platform.machine()).lower()
    if arch_name in ("x86_64", "amd64"):
        audit_arch = AUDIT_ARCH_X86_64
        denied = sorted(_DENIED_SYSCALLS_X86_64.values())
    elif arch_name in ("aarch64", "arm64"):
        audit_arch = AUDIT_ARCH_AARCH64
        denied = sorted(_DENIED_SYSCALLS_AARCH64.values())
    else:
        raise RuntimeError(f"Unsupported Linux architecture for seccomp-bpf: {arch_name}")

    # Instruction layout:
    # 0: load arch
    # 1: if arch == expected jump 1 else fall through to kill
    # 2: return KILL_PROCESS
    # 3: load syscall nr
    # 4 .. 4+N-1: for each denied nr, if eq jump to EPERM (offset = remaining) else next
    # 4+N: return ALLOW
    # 4+N+1: return ERRNO(EPERM)
    insns: list[tuple[int, int, int, int]] = [
        _stmt(BPF_LD | BPF_W | BPF_ABS, _OFFSET_ARCH),
        _jump(BPF_JMP | BPF_JEQ | BPF_K, audit_arch, 1, 0),
        _stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        _stmt(BPF_LD | BPF_W | BPF_ABS, _OFFSET_NR),
    ]
    n = len(denied)
    for idx, nr in enumerate(denied):
        # Jump over remaining checks + ALLOW statement to land on ERRNO(EPERM)
        jump_to_deny = n - idx
        insns.append(_jump(BPF_JMP | BPF_JEQ | BPF_K, nr, jump_to_deny, 0))
    insns.append(_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW))
    insns.append(_stmt(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (errno.EPERM & 0xFFFF)))
    return insns


def install_linux_seccomp_filter() -> bool:
    """Apply Linux rlimits + seccomp-bpf filter in-process. Returns True on Linux success."""
    if not sys.platform.startswith("linux"):
        return False

    # Block spawning child processes even before seccomp
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (ValueError, OSError):
        pass

    insns = build_seccomp_bpf_program()
    arr = (_SockFilter * len(insns))(*[_SockFilter(*i) for i in insns])
    prog = _SockFprog(len(insns), arr)

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int

    rc = libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")

    rc = libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(prog), 0, 0)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_SECCOMP) failed: {os.strerror(err)}")

    return True


def drop_root_privileges_linux() -> None:
    """Drop root UID/GID to nobody (65534) when running inside Colab as root."""
    if not sys.platform.startswith("linux"):
        return
    try:
        if os.geteuid() == 0:
            os.setgid(65534)
            os.setuid(65534)
    except OSError:
        pass


def serialize_bpf_for_test(insns: list[tuple[int, int, int, int]]) -> bytes:
    """Pack BPF instructions into standard 8-byte sock_filter binary format."""
    return b"".join(struct.pack("HBBI", *i) for i in insns)
