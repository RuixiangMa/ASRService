"""ASR Module Entry Point.

Run the WebSocket server:
    asr

Or with custom config:
    asr --config config/config.yaml
"""

import argparse
import os
import sys
from pathlib import Path


def _setup_pythonpath():
    """Ensure ASRService package is importable."""
    _script_path = Path(__file__).resolve()
    _pkg_dir = _script_path.parent.parent.parent
    if str(_pkg_dir) not in sys.path:
        sys.path.insert(0, str(_pkg_dir))


def cli_main():
    """CLI entry point that sets up paths and runs main."""
    _setup_pythonpath()

    from .core.server import main as server_main

    parser = argparse.ArgumentParser(description="ASR WebSocket Server")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).parent.parent / "config" / "config.yaml"),
        help="Path to config.yaml file",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override WebSocket host from config",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override WebSocket port from config",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Override vLLM API base URL from config",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name from config",
    )

    args = parser.parse_args()

    if args.host:
        os.environ["WS_HOST"] = str(args.host)
    if args.port:
        os.environ["WS_PORT"] = str(args.port)
    if args.api_base:
        os.environ["VLLM_API_BASE"] = str(args.api_base)
    if args.model:
        os.environ["VLLM_MODEL"] = str(args.model)

    sys.argv = ["server.py", "--config", args.config]
    server_main()


def main():
    """Main entry point for programmatic use."""
    cli_main()


if __name__ == "__main__":
    cli_main()
