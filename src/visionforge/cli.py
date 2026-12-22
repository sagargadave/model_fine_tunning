"""Unified VisionForge CLI entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="visionforge", description="VisionForge CV Model Portfolio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print portfolio metadata and registered model summary")

    serve_p = sub.add_parser("serve", help="Start the FastAPI server and interactive demo UI")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--reload", action="store_true")

    args = parser.parse_args()
    if args.command == "info":
        from visionforge import __version__
        from visionforge.registry.manager import ModelRegistry

        reg = ModelRegistry(Path("models/registry.json"))
        print(json.dumps({"version": __version__, "tasks": reg.list_tasks(), "models": reg.data.get("models", {})}, indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("visionforge.api.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
