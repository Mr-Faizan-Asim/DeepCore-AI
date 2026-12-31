"""JSON API.

POST   /ask                 {"question": "...", "thread_id": "optional"}  -> answer, sources, steps
DELETE /threads/<id>        forget a conversation
GET    /graph               the graph as a Mermaid diagram
GET    /health
"""

import re
import threading
from collections import OrderedDict

from flask import Flask, Response, jsonify, request

from .graph import RagGraph

_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def create_app(rag: RagGraph, max_threads: int = 1000) -> Flask:
    """Conversations live in memory. The oldest is forgotten once there are `max_threads`."""
    app = Flask("langgraph_rag")
    threads: OrderedDict[str, None] = OrderedDict()
    lock = threading.Lock()

    def touch(thread_id: str) -> None:
        with lock:
            threads[thread_id] = None
            threads.move_to_end(thread_id)
            while len(threads) > max_threads:
                rag.forget(threads.popitem(last=False)[0])

    @app.get("/health")
    def health():
        return jsonify(status="ok", chunks=len(rag.index.chunks), llm=rag.llm is not None, conversations=len(threads))

    @app.get("/graph")
    def graph():
        return Response(rag.mermaid(), mimetype="text/plain")

    @app.post("/ask")
    def ask():
        data = request.get_json(silent=True)
        question = data.get("question") if isinstance(data, dict) else None
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="'question' must be a non-empty string"), 400
        if len(question) > 2000:
            return jsonify(error="'question' must be at most 2000 characters"), 400
        thread_id = data.get("thread_id")
        if thread_id is not None and (not isinstance(thread_id, str) or not _THREAD_ID.match(thread_id)):
            return jsonify(error="'thread_id' must be 1 to 64 letters, digits, '-' or '_'"), 400
        answer = rag.ask(question, thread_id)
        touch(answer.thread_id)
        return jsonify(answer.to_dict())

    @app.delete("/threads/<thread_id>")
    def forget(thread_id: str):
        if not _THREAD_ID.match(thread_id):
            return jsonify(error="unknown thread"), 404
        with lock:
            threads.pop(thread_id, None)
        rag.forget(thread_id)
        return "", 204

    return app
