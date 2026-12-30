"""Command line: python -m plotfinder {chat,ask,serve,import-tmdb,eval}"""

import argparse
import sys
from pathlib import Path

from rag_pipeline.embedders import EMBEDDERS
from rag_pipeline.generators import llm_from_environment

from . import catalogue
from .conversation import Conversation
from .search import FilmSearch


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m plotfinder", description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=catalogue.BUILT_IN, help="film catalogue (.jsonl)")
    parser.add_argument("--embedder", choices=sorted(EMBEDDERS), default="lsa")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("chat", help="talk about films, with follow-up questions")
    commands.add_parser("ask", help="ask once").add_argument("message")
    serve = commands.add_parser("serve", help="start the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    tmdb = commands.add_parser("import-tmdb", help="build a catalogue from the Kaggle TMDB 5000 files")
    tmdb.add_argument("movies", type=Path, help="tmdb_5000_movies.csv")
    tmdb.add_argument("credits", type=Path, help="tmdb_5000_credits.csv")
    tmdb.add_argument("output", type=Path, help="catalogue to write (.jsonl)")
    commands.add_parser("eval", help="score plot search")
    args = parser.parse_args()

    try:
        if args.command == "import-tmdb":
            from .tmdb import read

            films, skipped = read(args.movies, args.credits)
            catalogue.save(films, args.output)
            print(f"Wrote {len(films)} films to {args.output}, skipped {skipped} incomplete rows")
            return 0
        search = FilmSearch(catalogue.load(args.catalogue), args.embedder)
        if args.command == "eval":
            from .evaluate import evaluate

            for split in ("dev", "test"):
                result = evaluate(search, split)
                missed = result.pop("missed")
                print(split, " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items()))
                print(*(f"    {line}" for line in missed), sep="\n")
        elif args.command == "serve":
            from .web import create_app

            create_app(search, llm_from_environment()).run(host=args.host, port=args.port)
        else:
            conversation = Conversation(search, llm=llm_from_environment())
            if args.command == "ask":
                print(conversation.send(args.message).text)
            else:
                print(f"{len(search.films)} films ready. Press Enter on an empty line to stop.")
                while message := input("\n> ").strip():
                    print(conversation.send(message).text)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
