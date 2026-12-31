"""Entry point for a production server, e.g. `gunicorn langgraph_rag.wsgi:app`.

Use one worker process: conversations are kept in that process's memory.
"""

import os
from pathlib import Path

from rag_pipeline.pipeline import DEFAULT_INDEX

from .graph import RagGraph
from .server import create_app

app = create_app(RagGraph.load(Path(os.environ.get("RAG_INDEX", DEFAULT_INDEX))))
