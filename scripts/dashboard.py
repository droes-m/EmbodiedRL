"""CLI entry point to launch the local EmbodiedRL live dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from embodied_rl.tracking import serve_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local EmbodiedRL live dashboard.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve_dashboard(args.runs_dir, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
