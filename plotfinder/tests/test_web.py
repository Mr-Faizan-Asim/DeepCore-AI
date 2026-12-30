import pytest

from plotfinder import catalogue
from plotfinder.search import FilmSearch
from plotfinder.web import create_app

SEARCH = FilmSearch(catalogue.load())


@pytest.fixture
def client():
    return create_app(SEARCH).test_client()


def chat(client, *messages):
    return client.post("/api/chat", json={"messages": list(messages)})


def test_page_and_health(client):
    assert b"PlotFinder" in client.get("/").data
    assert client.get("/health").get_json()["films"] == len(SEARCH.films)


def test_conversation_is_replayed(client):
    data = chat(client, "scary films", "but under 2 hours").get_json()
    assert data["understood"] == ["horror", "at most 119 minutes"]
    assert data["films"] and all("horror" in film["genres"] for film in data["films"])


def test_fact_has_text_and_no_films(client):
    data = chat(client, "who directed Parasite?").get_json()
    assert data["text"] == "Parasite (2019) was directed by Bong Joon-ho." and data["films"] == []


@pytest.mark.parametrize("body", [None, [], {}, {"messages": []}, {"messages": [1]}, {"messages": [" "]}, {"messages": ["x" * 501]}])
def test_bad_requests(client, body):
    assert client.post("/api/chat", json=body).status_code == 400


def test_llm_failure_is_not_leaked():
    class Broken:
        def complete(self, system, user):
            raise RuntimeError("secret internal address")

    response = chat(create_app(SEARCH, Broken()).test_client(), "funny films")
    assert response.status_code == 502 and "secret" not in response.get_data(as_text=True)


def test_llm_is_called_once_for_a_long_conversation():
    class Counting:
        calls = 0

        def complete(self, system, user):
            self.calls += 1
            return "Watch this [1]."

    llm = Counting()
    data = chat(create_app(SEARCH, llm).test_client(), "funny films", "more", "more").get_json()
    assert llm.calls == 1 and data["text"] == "Watch this [1]."
