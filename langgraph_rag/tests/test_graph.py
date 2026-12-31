import json

import pytest

from langgraph_rag.__main__ import main
from langgraph_rag.graph import CONTEXTUALIZE_PROMPT, GRADE_PROMPT, MAX_HISTORY, REWRITE_PROMPT, RagGraph, Settings
from langgraph_rag.grounding import check
from langgraph_rag.rewrite import VocabularyRewriter, is_follow_up, spellings, standalone, title_words
from langgraph_rag.server import create_app
from rag_pipeline.generators import SYSTEM_PROMPT
from rag_pipeline.pipeline import NOT_FOUND


def notebook(*cells):
    return json.dumps({"cells": [
        {"cell_type": kind, "source": [source], "outputs": [{"text": [out]}] if out else []}
        for kind, source, out in cells
    ]})


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    (root / "brain-tumour-classifier.ipynb").write_text(notebook(
        ("markdown", "# Brain tumour classifier\nMRI scans sorted into four classes.", ""),
        ("code", "base = EfficientNetB0(weights='imagenet', include_top=False)", ""),
        ("code", "history = model.fit(train, epochs=12, class_weight=weights)", ""),
        ("code", "model.evaluate(test)", "Test accuracy: 0.9713"),
    ))
    (root / "fraud-detection.ipynb").write_text(notebook(
        ("markdown", "# Credit card fraud detection\nTransactions labelled fraud or genuine.", ""),
        ("code", "X_res, y_res = SMOTE(random_state=42).fit_resample(X, y)", "Resampled to 568630 rows"),
        ("code", "clf = XGBClassifier(learning_rate=0.05, n_estimators=400)", ""),
        ("code", "print(accuracy_score(y_test, clf.predict(X_test)))", "0.9981"),
    ))
    (root / "notes.md").write_text(
        "# Weather\nRain is forecast for Thursday.\n\n# Crops\nWheat needs dry soil to be harvested."
    )
    return root


@pytest.fixture(scope="module")
def index(corpus):
    return RagGraph.build(corpus).index


@pytest.fixture
def rag(index):
    return RagGraph(index)


class FakeLlm:
    """Answers each kind of prompt from a script and records what it was asked."""

    def __init__(self, answers=(), grades=(), rewrites=(), contexts=(), fail=False):
        self.answers, self.grades = list(answers), list(grades)
        self.rewrites, self.contexts = list(rewrites), list(contexts)
        self.fail, self.calls = fail, []

    def complete(self, system, user):
        self.calls.append((system, user))
        if self.fail:
            raise RuntimeError("LLM request failed: HTTP 503")
        if system == GRADE_PROMPT:
            return self.grades.pop(0) if self.grades else "1"
        if system == REWRITE_PROMPT:
            return self.rewrites.pop(0)
        if system == CONTEXTUALIZE_PROMPT:
            return self.contexts.pop(0)
        assert system.startswith(SYSTEM_PROMPT)
        return self.answers.pop(0)

    def asked(self, prompt):
        return [user for system, user in self.calls if system.startswith(prompt)]


# ----- offline graph ------------------------------------------------------------------------


def test_answers_with_citations_offline(rag):
    answer = rag.ask("Which base model does the brain tumour classifier use?")
    assert answer.found and answer.generator == "extractive"
    assert "EfficientNetB0" in answer.text
    assert answer.steps[0] == "contextualize" and answer.steps[-1] == "remember"
    assert "brain-tumour-classifier.ipynb" in {answer.hits[n - 1].chunk.source for n in answer.cited}


def test_off_topic_question_is_refused(rag):
    answer = rag.ask("Who won the football world cup in 2018?")
    assert not answer.found and answer.text == NOT_FOUND and answer.hits == []
    assert "refuse" in answer.steps


def test_rewrite_fixes_american_spelling(rag, index):
    question = "What test accuracy did the tumor classifier reach?"
    assert max(h.coverage for h in index.search(question)) < Settings().confident
    answer = rag.ask(question)
    assert "rewrite" in answer.steps and answer.steps.count("retrieve") == 2
    assert "tumour" in answer.query
    assert answer.found and "0.9713" in answer.text


def test_ambiguous_search_with_nothing_to_rewrite_is_answered_once(rag, index):
    question = "Which soil does barley need?"
    assert 0.3 <= max(h.coverage for h in index.search(question)) < Settings().confident
    answer = rag.ask(question)
    assert answer.steps.count("rewrite") == 1 and answer.steps.count("retrieve") == 1
    assert answer.found and "dry soil" in answer.text


def test_confident_search_skips_the_rewrite(rag):
    assert "rewrite" not in rag.ask("How is wheat harvested in dry weather?").steps


def test_nothing_relevant_after_rewrite_is_refused(rag):
    answer = rag.ask("Is wheat grown in Freedonia?")
    assert answer.steps == ["contextualize", "retrieve", "grade", "rewrite", "refuse", "remember"]


def test_follow_up_uses_the_conversation(rag):
    first = rag.ask("Which base model does the brain tumour classifier use?")
    follow_up = rag.ask("What test accuracy did it reach?", first.thread_id)
    assert "brain tumour classifier" in follow_up.query
    assert "0.9713" in follow_up.text
    alone = rag.ask("What test accuracy did it reach?")
    assert alone.query == "What test accuracy did it reach?"


def test_each_turn_starts_fresh_but_history_grows(rag):
    thread = rag.ask("Who won the football world cup in 2018?").thread_id
    answer = rag.ask("How is class imbalance handled for credit card fraud?", thread)
    assert answer.found and "SMOTE" in answer.text
    assert answer.steps.count("retrieve") == 1
    history = rag.graph.get_state({"configurable": {"thread_id": thread}}).values["history"]
    assert [turn["found"] for turn in history] == [False, True]
    assert history[1]["sources"] == ["fraud-detection.ipynb"]
    rag.forget(thread)
    assert rag.graph.get_state({"configurable": {"thread_id": thread}}).values == {}


def test_empty_question_is_rejected(rag):
    with pytest.raises(ValueError):
        rag.ask("   ")


def test_graph_draws_as_mermaid(rag):
    diagram = rag.mermaid()
    for node in ("contextualize", "retrieve", "grade", "rewrite", "generate", "check", "refuse", "remember"):
        assert node in diagram


# ----- with an LLM --------------------------------------------------------------------------


def test_llm_answer_with_invented_number_is_retried(index):
    llm = FakeLlm(answers=["It reached 0.99 accuracy [1].", "It reached 97.13% accuracy [1]."])
    answer = RagGraph(index, llm).ask("What test accuracy did the brain tumour classifier reach?")
    assert answer.text == "It reached 97.13% accuracy [1]." and answer.generator == "llm"
    assert answer.steps.count("generate") == 2
    retry_prompt = [system for system, _ in llm.calls if system.startswith(SYSTEM_PROMPT)][1]
    assert "0.99" in retry_prompt


def test_llm_falls_back_to_quotes_when_never_grounded(index):
    llm = FakeLlm(answers=["About 0.99 [1].", "Roughly 0.98 [1]."])
    answer = RagGraph(index, llm).ask("What test accuracy did the brain tumour classifier reach?")
    assert answer.generator == "extractive (LLM fallback)"
    assert "0.9713" in answer.text and "0.98" not in answer.text


def test_llm_refusing_on_retry_ends_the_turn(index):
    llm = FakeLlm(answers=["About 0.99 [1].", NOT_FOUND])
    answer = RagGraph(index, llm).ask("What test accuracy did the brain tumour classifier reach?")
    assert not answer.found and answer.steps.count("generate") == 2 and answer.steps[-1] == "remember"


def test_history_keeps_the_latest_turns(index):
    rag = RagGraph(index)
    thread = rag.ask("Who won the football world cup in 2018?").thread_id
    for _ in range(MAX_HISTORY + 2):
        rag.ask("How is wheat harvested in dry weather?", thread)
    history = rag.graph.get_state({"configurable": {"thread_id": thread}}).values["history"]
    assert len(history) == MAX_HISTORY and all(turn["found"] for turn in history)


def test_llm_grader_rejects_then_rewrite_searches_again(index):
    llm = FakeLlm(grades=["none", "1, 2"], rewrites=["brain tumour classifier test accuracy"],
                  answers=["0.9713 [1]"])
    answer = RagGraph(index, llm).ask("How well does the MRI model score?")
    assert answer.query == "brain tumour classifier test accuracy"
    assert answer.steps.count("retrieve") == 2 and answer.found
    assert len(answer.hits) == 2


def test_llm_grader_none_twice_is_refused(index):
    llm = FakeLlm(grades=["none", "none", "none"], rewrites=["first try", "second try"])
    answer = RagGraph(index, llm).ask("What colour is the sky on Mars?")
    assert not answer.found and answer.steps.count("rewrite") == 2


def test_llm_refusal_is_passed_on(index):
    llm = FakeLlm(answers=[NOT_FOUND])
    answer = RagGraph(index, llm).ask("Which optimiser trained the brain tumour classifier?")
    assert not answer.found and answer.text == NOT_FOUND


def test_llm_contextualizes_follow_ups(index):
    llm = FakeLlm(answers=["EfficientNetB0 [1]", "0.9713 [1]"],
                  contexts=["What test accuracy did the brain tumour classifier reach?"])
    rag = RagGraph(index, llm)
    first = rag.ask("Which base model does the brain tumour classifier use?")
    second = rag.ask("And its score?", first.thread_id)
    assert second.query == "What test accuracy did the brain tumour classifier reach?"
    assert "EfficientNetB0 [1]" in llm.asked(CONTEXTUALIZE_PROMPT)[0]


def test_graph_still_answers_when_llm_is_down(index):
    answer = RagGraph(index, FakeLlm(fail=True)).ask("Which base model does the brain tumour classifier use?")
    assert answer.found and answer.generator == "extractive (LLM fallback)"
    assert "EfficientNetB0" in answer.text


# ----- grounding ----------------------------------------------------------------------------


@pytest.mark.parametrize("answer, ok", [
    ("Accuracy was 0.9713 [1].", True),
    ("Accuracy was 97.13% [1].", True),
    ("Accuracy was 97.1% [1].", True),
    ("It cost 1,830 [2].", True),
    ("1. Trained for 12 epochs [1]\n2. Evaluated [1]", True),
    ("Accuracy was 0.9713.", False),
    ("Accuracy was 0.9713 [3].", False),
    ("Accuracy was 0.95 [1].", False),
])
def test_grounding_check(answer, ok):
    passages = ["epochs=12 Test accuracy: 0.9713", "total cost 1830"]
    assert (check(answer, passages) == "") is ok


def test_grounding_allows_numbers_from_the_question():
    assert check("Yes, 2018 [1].", ["no numbers here"], "Was it 2018?") == ""


# ----- rewriting ----------------------------------------------------------------------------


def test_spellings_and_follow_ups():
    assert spellings("tumor") == ["tumour"] and "modeling" in spellings("modelling")
    assert is_follow_up("What accuracy did it get?") and is_follow_up("And the batch size?")
    assert not is_follow_up("What accuracy did the tumour classifier get?")
    assert title_words("Predictive Maintenance (v2).ipynb") == "Predictive Maintenance v2"
    assert title_words("Predictive Maintenance for Heavy Duty Fleet Vehicles: End-to-End") == \
        "Predictive Maintenance for Heavy Duty Fleet Vehicles End to End"
    history = [{"query": "q", "sources": ["llm-daigt-excluded-prompts.ipynb"]}]
    assert standalone("Which n-grams does it use?", history) == "Which n-grams does it use? llm daigt excluded prompts"
    assert standalone("Which n-grams?", history) == "Which n-grams?"


def test_vocabulary_rewriter(index):
    rewriter = VocabularyRewriter(index)
    assert rewriter.rewrite("What lr does XGBoost use?") == "What lr learning rate does XGBoost use?"
    assert rewriter.rewrite("Was the tumor scan resampled?") == "Was the tumour scan resampled?"
    assert rewriter.rewrite("Which acuracy was printed?") == "Which accuracy was printed?"
    # Short or unknown words with no close spelling stay as typed.
    assert rewriter.rewrite("Best hiking boots for winter in Freedonia") == "Best hiking boots for winter in Freedonia"


# ----- API and command line -----------------------------------------------------------------


def test_api_keeps_conversations_by_thread(index):
    client = create_app(RagGraph(index)).test_client()
    assert client.get("/health").get_json()["status"] == "ok"
    first = client.post("/ask", json={"question": "Which base model does the brain tumour classifier use?"}).get_json()
    assert first["found"] and first["thread_id"] and first["steps"][-1] == "remember"
    assert any(source["cited"] for source in first["sources"])
    follow_up = client.post("/ask", json={"question": "What test accuracy did it reach?", "thread_id": first["thread_id"]})
    assert "0.9713" in follow_up.get_json()["answer"]
    assert client.delete(f"/threads/{first['thread_id']}").status_code == 204
    assert "contextualize" in client.get("/graph").get_data(as_text=True)


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": 3}, {"question": "x" * 2001},
                                  {"question": "hi", "thread_id": "../etc"}, {"question": "hi", "thread_id": 5}])
def test_api_rejects_bad_requests(index, body):
    client = create_app(RagGraph(index)).test_client()
    assert client.post("/ask", json=body).status_code == 400


def test_api_forgets_the_oldest_conversation(index):
    client = create_app(RagGraph(index), max_threads=1).test_client()
    first = client.post("/ask", json={"question": "Which base model does the brain tumour classifier use?"}).get_json()
    client.post("/ask", json={"question": "How is class imbalance handled for credit card fraud?"})
    again = client.post("/ask", json={"question": "What test accuracy did it reach?", "thread_id": first["thread_id"]})
    assert again.get_json()["query"] == "What test accuracy did it reach?"


def test_cli_ingest_ask_and_graph(corpus, tmp_path, capsys):
    folder = tmp_path / "index"
    assert main(["--index", str(folder), "ingest", "--corpus", str(corpus)]) == 0
    assert main(["--index", str(folder), "ask", "--trace", "Which base model does the brain tumour classifier use?"]) == 0
    out = capsys.readouterr().out
    assert "EfficientNetB0" in out and "Steps: contextualize -> retrieve" in out
    assert main(["--index", str(folder), "graph"]) == 0
    assert "graph TD" in capsys.readouterr().out
    assert main(["--index", str(tmp_path / "missing"), "ask", "hello"]) == 1
