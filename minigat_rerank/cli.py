"""Command-line interface (`minigat-rerank`) for querying, indexing, and inspecting SQLite knowledge graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from minigat_rerank.hub import from_pretrained
from minigat_rerank.mcp_server.server import MiniGATGraphService


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="minigat-rerank", description="MiniGAT-Rerank CPU CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_query = sub.add_parser("query", help="Retrieve and rerank from a SQLite knowledge graph.")
    p_query.add_argument("--db", type=Path, required=True)
    p_query.add_argument("--model", type=str, required=True, help="Local bundle path or HF repo ID.")
    p_query.add_argument("--mode", choices=("ultralight", "hybrid"), default="ultralight")
    p_query.add_argument("--use-int8", action="store_true")
    p_query.add_argument("--domain", type=str, default="general")
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.add_argument("--read-only", action="store_true")
    p_query.add_argument("query", type=str)

    p_stats = sub.add_parser("stats", help="Print graph statistics and conflict counts.")
    p_stats.add_argument("--db", type=Path, required=True)
    p_stats.add_argument("--model", type=str, required=True)
    p_stats.add_argument("--read-only", action="store_true")

    args = parser.parse_args(argv)
    engine = from_pretrained(args.model, mode=getattr(args, "mode", "ultralight"), use_int8=getattr(args, "use_int8", False))
    service = MiniGATGraphService(db_path=args.db, engine=engine, read_only=args.read_only)
    try:
        if args.command == "query":
            out = service.graph_retrieve(args.query, top_k=args.top_k, domain=args.domain)
        else:
            out = {"stats": service.get_stats(), "conflicts": service.get_conflicts(limit=20)}
        print(json.dumps(out, indent=2, ensure_ascii=False))
    finally:
        service.close()


if __name__ == "__main__":
    main()
