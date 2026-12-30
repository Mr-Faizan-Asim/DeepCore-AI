import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from rag_pipeline.chunking import chunk_sections
from rag_pipeline.generators import ExtractiveGenerator, LlmGenerator, default_generator
from rag_pipeline.loaders import Section, iter_files, load_file
from rag_pipeline.pipeline import NOT_FOUND, RagPipeline
from rag_pipeline.server import create_app
from rag_pipeline.text import tokenize


def notebook(*cells):
    return json.dumps({"cells": [
        {"cell_type": kind, "source": [source], "outputs": [{"text": [out]}] if out else []}
        for kind, source, out in cells
    ]})


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "tumour.ipynb").write_text(notebook(
        ("markdown", "# Brain tumour classifier", ""),
        ("code", "model = EfficientNetB0(weights='imagenet')", ""),
        ("code", "model.evaluate(test)", "Accuracy: 0.9713"),
    ))
    (root / "House prices").write_text(notebook(("code", "df.bedrooms.fillna(df.bedrooms.median())", "")))
    (root / "notes.md").write_text("# Weather\nRain is forecast for Thursday.\n\n# Crops\nWheat needs dry soil.")
    (root / "LICENSE").write_text("Do anything you like")
    (root / ".secret.txt").write_text("hidden password")
    return root


@pytest.fixture
def pipeline(corpus):
    return RagPipeline.build(corpus, generator=ExtractiveGenerator())


def test_tokenize_splits_identifiers_and_stems():
    tokens = tokenize("RandomForestClassifier read_csv handled")
    assert {"random", "forest", "csv"} <= set(tokens)
    assert tokenize("handled classifiers") == tokenize("handling classifier")


def test_loader_reads_extensionless_notebooks_and_skips_hidden_files(corpus):
    assert ".secret.txt" not in [p.name for p in iter_files(corpus)]
    assert any("median" in s.text for s in load_file(corpus / "House prices", corpus))
    assert load_file(corpus / "LICENSE", corpus) == []


def test_loader_caps_each_output_separately(tmp_path):
    cell = {"cell_type": "code", "source": "x", "outputs": [
        {"text": "a" * 9000}, {"text": "shape (4857, 32)"}, {"text": "b" * 9000}]}
    path = tmp_path / "n.ipynb"
    path.write_text(json.dumps({"cells": [cell]}))
    assert "shape (4857, 32)" in load_file(path, tmp_path)[-1].text


def test_broken_notebook_is_skipped(tmp_path):
    path = tmp_path / "bad.ipynb"
    path.write_text("{not json")
    assert load_file(path, tmp_path) == []


def test_chunks_respect_size_and_lose_nothing():
    text = "\n".join(f"line {i} " + "x" * (i % 90) for i in range(300)) + "\n" + "y" * 2500
    chunks = chunk_sections([Section("a.py", "file", "", text)], size=400, overlap=80)
    assert max(len(c.text) for c in chunks) <= 400
    joined = "\n".join(c.text for c in chunks)
    assert all(f"line {i} " in joined for i in range(300))


def test_small_cells_merge_and_duplicates_are_dropped():
    cells = [Section("n.ipynb", f"cell {i}", "", f"value {i}") for i in range(1, 4)]
    chunks = chunk_sections(cells)
    assert [c.location for c in chunks] == ["cells 1-3"]
    same = [Section(name, "file", "", "identical") for name in ("a.py", "b.py")]
    assert len(chunk_sections(same)) == 1


def test_answers_with_the_right_source(pipeline):
    answer = pipeline.ask("What accuracy does the brain tumour classifier reach?")
    assert answer.found and "0.9713" in answer.text
    assert answer.hits[min(answer.cited) - 1].chunk.source == "tumour.ipynb"


def test_refuses_unrelated_and_rejects_empty_questions(pipeline):
    answer = pipeline.ask("Who painted the Mona Lisa?")
    assert not answer.found and answer.text == NOT_FOUND and answer.hits == []
    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_index_survives_save_and_load(pipeline, tmp_path):
    pipeline.index.save(tmp_path / "index")
    pipeline.index.save(tmp_path / "index")  # replacing an index works
    loaded = RagPipeline.load(tmp_path / "index", generator=ExtractiveGenerator())
    question = "How are missing bedrooms filled?"
    assert loaded.ask(question).to_dict() == pipeline.ask(question).to_dict()


def test_save_never_deletes_a_folder_that_is_not_an_index(pipeline, corpus):
    with pytest.raises(ValueError):
        pipeline.index.save(corpus)
    assert (corpus / "notes.md").exists()


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_every_search_mode_finds_the_passage(pipeline, mode):
    assert "Rain" in pipeline.index.search("rain on Thursday", mode=mode)[0].chunk.text


def test_minilm_embedder_with_a_stand_in_model(corpus, monkeypatch):
    class FakeModel:
        def __init__(self, name):
            assert name.endswith("all-MiniLM-L6-v2")

        def encode(self, texts, convert_to_numpy):
            return np.array([[len(t), t.count("a") + 1.0] for t in texts])

    fake = types.SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    built = RagPipeline.build(corpus, "minilm", generator=ExtractiveGenerator())
    assert built.ask("brain tumour accuracy").found


@pytest.fixture
def llm_server():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(seen.get("status", 200))
            self.end_headers()
            reply = {"choices": [{"message": {"content": "It reached 0.9713 [1], see also [99]."}}]}
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    server.shutdown()


def test_llm_receives_passages_and_bad_citations_are_removed(corpus, llm_server):
    url, seen = llm_server
    pipeline = RagPipeline.build(corpus, generator=LlmGenerator(url, "test-model", "key"))
    answer = pipeline.ask("What accuracy does the brain tumour classifier reach?")
    assert answer.text == "It reached 0.9713 [1], see also." and answer.cited == {1}
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer key"
    assert "Accuracy: 0.9713" in seen["body"]["messages"][1]["content"]


def test_llm_is_not_called_for_unrelated_questions(corpus, llm_server):
    url, seen = llm_server
    pipeline = RagPipeline.build(corpus, generator=LlmGenerator(url, "test-model"))
    assert not pipeline.ask("Who painted the Mona Lisa?").found
    assert "body" not in seen


def test_llm_errors_are_reported(corpus, llm_server):
    url, seen = llm_server
    seen["status"] = 500
    pipeline = RagPipeline.build(corpus, generator=LlmGenerator(url, "test-model"))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        pipeline.ask("brain tumour accuracy")
    assert create_app(pipeline).test_client().post("/ask", json={"question": "brain tumour"}).status_code == 502


def test_generator_is_chosen_from_the_environment(monkeypatch):
    monkeypatch.delenv("RAG_LLM_MODEL", raising=False)
    assert default_generator().name == "extractive"
    monkeypatch.setenv("RAG_LLM_MODEL", "llama3.2")
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://localhost:11434/v1")
    assert default_generator().url == "http://localhost:11434/v1/chat/completions"


def test_api(pipeline):
    client = create_app(pipeline).test_client()
    assert client.get("/health").get_json()["status"] == "ok"
    data = client.post("/ask", json={"question": "brain tumour accuracy"}).get_json()
    assert data["found"] and any(source["cited"] for source in data["sources"])
    for bad in ({}, {"question": " "}, {"question": "x", "k": 0}, {"question": "x", "k": "5"}, []):
        assert client.post("/ask", json=bad).status_code == 400
