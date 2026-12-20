"""CLI entry point to launch the local EmbodiedRL live dashboard (RLVR + Gate B1 + Colab)."""

from __future__ import annotations

import argparse
from pathlib import Path

from embodied_rl.tracking import serve_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local EmbodiedRL live dashboard.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset directory (default: sibling ./data)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--auto-port", action="store_true", help="Automatically step port+1..port+14 if port is busy.")
    args = parser.parse_args()
    serve_dashboard(args.runs_dir, host=args.host, port=args.port, data_dir=args.data_dir, auto_port=args.auto_port)


if __name__ == "__main__":
    main()
