"""Web app. The browser sends the whole conversation, so the server keeps no sessions."""

from flask import Flask, jsonify, request

from .answers import duration, notes, reason
from .conversation import Conversation, Reply
from .query import QueryParser
from .search import FilmSearch

MAX_MESSAGES = 30
MAX_LENGTH = 500


def create_app(search: FilmSearch, llm=None) -> Flask:
    app = Flask(__name__)
    parser = QueryParser(search.films)

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok", films=len(search.films), writes_with_llm=llm is not None)

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True)
        messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(messages, list) or not messages:
            return jsonify(error="'messages' must be a list with at least one message"), 400
        messages = messages[-MAX_MESSAGES:]
        if not all(isinstance(m, str) and m.strip() and len(m) <= MAX_LENGTH for m in messages):
            return jsonify(error=f"Every message must be text of 1 to {MAX_LENGTH} characters"), 400
        conversation = Conversation(search, parser, llm)
        for earlier in messages[:-1]:
            conversation.update(earlier)
        try:
            return jsonify(_to_json(conversation.send(messages[-1]), llm is not None))
        except RuntimeError as error:
            app.logger.warning("%s", error)
            return jsonify(error="The language model did not answer. Please try again."), 502

    return app


def _to_json(reply: Reply, written: bool) -> dict:
    results = reply.results
    if results is None or not results.matches:
        return {"text": reply.text, "films": [], "understood": []}
    query = reply.query
    understood = results.filters.describe()
    if query.similar_to:
        understood.insert(0, f"like {query.similar_to.title}")
    return {
        "text": reply.text if written else " ".join(notes(results)),
        "understood": understood,
        "films": [
            {
                "title": m.film.title,
                "year": m.film.year,
                "runtime": duration(m.film.runtime),
                "genres": m.film.genres,
                "directors": m.film.directors,
                "cast": m.film.cast[:3],
                "plot": m.film.plot,
                "reason": reason(m, query),
            }
            for m in results.matches
        ],
    }
