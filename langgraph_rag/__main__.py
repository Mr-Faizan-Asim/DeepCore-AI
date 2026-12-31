"""Command line: python -m langgraph_rag {ingest,ask,serve,graph,eval}"""

import argparse
import sys
import uuid
from pathlib import Path

from rag_pipeline.embedders import EMBEDDERS
from rag_pipeline.generators import ExtractiveGenerator
from rag_pipeline.pipeline import DEFAULT_CORPUS, DEFAULT_INDEX, RagPipeline

from .graph import GraphAnswer, RagGraph


def _load(index: Path) -> RagGraph:
    if not (index / "manifest.json").exists():
        raise ValueError("No index yet: run `python -m langgraph_rag ingest` first")
    return RagGraph.load(index)


def _print(answer: GraphAnswer, trace: bool) -> None:
    print(f"\n{answer.text}")
    if answer.cited:
        print("\nSources:")
        for number in sorted(answer.cited):
            hit = answer.hits[number - 1]
            heading = f" ({hit.chunk.heading})" if hit.chunk.heading else ""
            print(f"  [{number}] {hit.chunk.source}, {hit.chunk.location}{heading}")
    if trace:
        print(f"\nSteps: {' -> '.join(answer.steps)}")
        if answer.query != answer.question:
            print(f"Searched for: {answer.query}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m langgraph_rag", description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="index folder")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="build the index (shared with rag_pipeline)")
    ingest.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="folder to index")
    ingest.add_argument("--embedder", choices=sorted(EMBEDDERS), default="lsa")
    ask = commands.add_parser("ask", help="ask a question, or start a conversation without one")
    ask.add_argument("question", nargs="?")
    ask.add_argument("--trace", action="store_true", help="show the graph steps and the search query")
    serve = commands.add_parser("serve", help="start the JSON API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    commands.add_parser("graph", help="print the graph as a Mermaid diagram")
    commands.add_parser("eval", help="compare with rag_pipeline on the test questions")
    args = parser.parse_args(argv)

    try:
        if args.command == "ingest":
            index = RagPipeline.build(args.corpus, args.embedder, generator=ExtractiveGenerator()).index
            index.save(args.index)
            files = len({chunk.source for chunk in index.chunks})
            print(f"Indexed {len(index.chunks)} chunks from {files} files into {args.index}")
            return 0
        rag = _load(args.index)
        if args.command == "ask":
            if args.question:
                _print(rag.ask(args.question), args.trace)
            else:
                thread_id = uuid.uuid4().hex  # one conversation, so follow-ups work
                print("Ask a question, or press Enter on an empty line to stop.")
                while question := input("\n> ").strip():
                    _print(rag.ask(question, thread_id), args.trace)
        elif args.command == "graph":
            print(rag.mermaid())
        elif args.command == "eval":
            from .evaluate import run

            for split, system, score in run(rag):
                values = " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in score.items())
                print(f"{split:<11} {system:<26} {values}")
        elif args.command == "serve":
            from .server import create_app

            create_app(rag).run(host=args.host, port=args.port)
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
