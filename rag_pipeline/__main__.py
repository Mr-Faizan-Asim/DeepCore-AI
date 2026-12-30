"""Command line: python -m rag_pipeline {ingest,ask,eval,serve}"""

import argparse
import sys
from pathlib import Path

from .embedders import EMBEDDERS
from .pipeline import DEFAULT_CORPUS, DEFAULT_INDEX, RagPipeline


def _load(index: Path) -> RagPipeline:
    if not (index / "manifest.json").exists():
        raise ValueError("No index yet: run `python -m rag_pipeline ingest` first")
    return RagPipeline.load(index)


def _ask(pipeline: RagPipeline, question: str, k: int) -> None:
    answer = pipeline.ask(question, k)
    print(f"\n{answer.text}")
    if answer.cited:
        print("\nSources:")
        for number in sorted(answer.cited):
            hit = answer.hits[number - 1]
            heading = f" ({hit.chunk.heading})" if hit.chunk.heading else ""
            print(f"  [{number}] {hit.chunk.source}, {hit.chunk.location}{heading}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_pipeline", description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="index folder")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="build the index")
    ingest.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="folder to index")
    ingest.add_argument("--embedder", choices=sorted(EMBEDDERS), default="lsa")
    ask = commands.add_parser("ask", help="ask a question, or start a chat without one")
    ask.add_argument("question", nargs="?")
    ask.add_argument("-k", type=int, default=8, help="passages to retrieve")
    commands.add_parser("eval", help="score retrieval on the test questions")
    serve = commands.add_parser("serve", help="start the JSON API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    try:
        if args.command == "ingest":
            pipeline = RagPipeline.build(args.corpus, args.embedder)
            pipeline.index.save(args.index)
            files = len({chunk.source for chunk in pipeline.index.chunks})
            print(f"Indexed {len(pipeline.index.chunks)} chunks from {files} files into {args.index}")
            return 0
        pipeline = _load(args.index)
        if args.command == "ask":
            if args.question:
                _ask(pipeline, args.question, args.k)
            else:
                print("Ask a question, or press Enter on an empty line to stop.")
                while question := input("\n> ").strip():
                    _ask(pipeline, question, args.k)
        elif args.command == "eval":
            from .evaluate import evaluate

            for split in ("dev", "test"):
                for mode in ("keyword", "dense", "hybrid"):
                    result = evaluate(pipeline, split, mode)
                    missed, wrong = result.pop("missed"), result.pop("should_have_refused")
                    print(split, " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items()))
                    for question in missed:
                        print(f"    missed: {question}")
                    for question in wrong:
                        print(f"    should have refused: {question}")
        elif args.command == "serve":
            from .server import create_app

            create_app(pipeline).run(host=args.host, port=args.port)
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
