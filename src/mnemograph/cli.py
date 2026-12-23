"""One console invocation owns one local store, including long-lived servers."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import get_args

from . import DatabaseConfig, MemoryEngine, SQLiteMemoryStore, ValidationError
from .interfaces import Generation, failure, remember
from .retrieval import Mode


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="mnemograph")
    root.add_argument("--db", type=Path, default=Path("memory.db"))
    root.add_argument("--model", action="store_true", help="use cached MiniLM (model extra)")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("init", "stats", "mcp"):
        commands.add_parser(name)
    for name in ("get", "forget"):
        commands.add_parser(name).add_argument("--source", required=True)
    write = commands.add_parser("remember")
    write.add_argument("--source", required=True)
    body = write.add_mutually_exclusive_group(required=True)
    body.add_argument("--text")
    body.add_argument("--file", type=Path)
    recall = commands.add_parser("recall")
    recall.add_argument("--query", required=True)
    recall.add_argument("--top-k", type=int, default=5)
    recall.add_argument("--mode", choices=get_args(Mode), default="lexical")
    recall.add_argument("--ann", action="store_true")
    recall.add_argument("--exact-fallback", action="store_true")
    recall.add_argument("--json", action="store_true", help="full scores and citations")
    commands.add_parser("graph").add_argument("--limit", type=int, default=40)
    commands.add_parser("rebuild").add_argument(
        "--reindex",
        action="store_true",
        help="explicitly encode every chunk with cached MiniLM and swap model",
    )
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return root


def execute(engine: MemoryEngine, args: argparse.Namespace):
    match args.command:
        case "init" | "stats":
            return engine.stats()
        case "remember":
            text = args.text
            if args.file:
                limit = engine.store.config.max_text_bytes
                with args.file.open("rb") as stream:
                    raw = stream.read(limit + 1)
                if len(raw) > limit:
                    raise ValidationError("file too large")
                text = raw.decode()
            return remember(engine, args.source, text)
        case "get":
            return engine.get_document(args.source)
        case "forget":
            return Generation(engine.forget(args.source))
        case "graph":
            return engine.get_graph(args.limit)
        case "recall":
            return engine.recall(
                args.query,
                args.top_k,
                args.mode,
                use_ann=args.ann,
                exact_fallback=args.exact_fallback,
            )
        case "rebuild":
            if args.reindex:
                from .embeddings import MiniLM

                return Generation(engine.reindex_embeddings(MiniLM()))
            return Generation(engine.rebuild_indexes())
        case "serve":
            import uvicorn

            from .api import create_app

            uvicorn.run(
                create_app(engine), host=args.host, port=args.port, workers=1, access_log=False
            )
        case "mcp":
            import asyncio

            from .mcp_server import run

            asyncio.run(run(engine))


def main() -> int:
    args = parser().parse_args()
    try:
        provider = None
        if args.model and not getattr(args, "reindex", False):
            from .embeddings import MiniLM

            provider = MiniLM()
        with SQLiteMemoryStore(DatabaseConfig(args.db)) as store:
            result = execute(MemoryEngine(store, provider=provider), args)
            if args.command == "recall" and not args.json:
                for hit in result.hits:
                    print(
                        f"{hit.rank}. [{hit.chunk_id}] {hit.source_key!a} r{hit.revision}: {hit.text!a}"
                    )
            elif result is not None:
                print(json.dumps(asdict(result)))
        return 0
    except Exception as exc:  # noqa: BLE001 - redact failures at the transport boundary
        _, error = failure(exc)
        print(json.dumps(asdict(error)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
