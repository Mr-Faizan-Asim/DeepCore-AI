"""Small JSON API: POST /ask {"question": "...", "k": 8} and GET /health."""

from flask import Flask, jsonify, request

from .pipeline import RagPipeline


def create_app(pipeline: RagPipeline) -> Flask:
    app = Flask("rag_pipeline")

    @app.get("/health")
    def health():
        return jsonify(status="ok", chunks=len(pipeline.index.chunks), generator=pipeline.generator.name)

    @app.post("/ask")
    def ask():
        data = request.get_json(silent=True)
        question = data.get("question") if isinstance(data, dict) else None
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="'question' must be a non-empty string"), 400
        k = data.get("k", 8)
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
            return jsonify(error="'k' must be a whole number from 1 to 20"), 400
        try:
            return jsonify(pipeline.ask(question, k).to_dict())
        except RuntimeError as error:
            return jsonify(error=str(error)), 502

    return app
