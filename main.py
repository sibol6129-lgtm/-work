"""Unified CLI specified by the assignment. Normal operation uses neural models."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from experiment2.agent import Agent, parse_topics
from experiment2.models import create_backend
from experiment2.store import VectorStore


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=Path(".local_index/index.sqlite3"))
    p.add_argument("--backend", choices=["neural", "demo"], default="neural",
                   help="demo is offline regression only, not a pretrained model")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ["index_papers", "index_images"]:
        sp = sub.add_parser(cmd)
        sp.add_argument("dir_path", type=Path)
        sp.add_argument("--force", action="store_true")
    sp = sub.add_parser("add_paper")
    sp.add_argument("path", type=Path)
    sp.add_argument("--topics", required=True)
    sp.add_argument("--out-dir", type=Path)
    sp.add_argument("--dry-run", action="store_true")
    sp = sub.add_parser("organize_papers")
    sp.add_argument("dir_path", type=Path)
    sp.add_argument("--topics", required=True)
    sp.add_argument("--dry-run", action="store_true")
    for cmd in ["search_paper", "search_image"]:
        sp = sub.add_parser(cmd)
        sp.add_argument("query")
        sp.add_argument("--top-k", type=int, default=5)
        sp.add_argument("--files-only", action="store_true")
    return p


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.batch_size < 1 or getattr(args, "top_k", 1) < 1:
        parser().error("--batch-size and --top-k must be positive")
    if args.backend == "demo":
        print("OFFLINE DEMO: hashed words / RGB only; no neural inference.", file=sys.stderr)
    store = VectorStore(args.db)
    agent = Agent(create_backend(args.backend, args.device, args.batch_size), store)
    try:
        c = args.command
        if c == "index_papers":
            result = agent.index_papers(args.dir_path, args.force)
        elif c == "index_images":
            result = agent.index_images(args.dir_path, args.force, args.batch_size)
        elif c == "add_paper":
            result = agent.add_paper(args.path, parse_topics(args.topics), args.out_dir, args.dry_run)
        elif c == "organize_papers":
            result = agent.organize_papers(args.dir_path, parse_topics(args.topics), args.dry_run)
        elif c == "search_paper":
            result = agent.search_paper(args.query, args.top_k)
        else:
            result = agent.search_image(args.query, args.top_k)
        if getattr(args, "files_only", False):
            result = [r["path"] for r in result]
        emit(result)
        if isinstance(result, dict) and result.get("failed", 0):
            return 1
        if c == "organize_papers" and any("error" in r for r in result):
            return 1
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
