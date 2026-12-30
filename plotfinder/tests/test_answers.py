import pytest

from plotfinder import answers, catalogue
from plotfinder.query import QueryParser
from plotfinder.search import FilmSearch

FILMS = catalogue.load()
PARSER = QueryParser(FILMS)
SEARCH = FilmSearch(FILMS)
HEAT = next(film for film in FILMS if film.title == "Heat")


def reply(text, llm=None):
    query = PARSER.parse(text)
    return answers.recommend(query, SEARCH.search(query), llm)


@pytest.mark.parametrize("question, expected", [
    ("Who directed Heat?", "Heat (1995) was directed by Michael Mann."),
    ("How long is Heat?", "Heat (1995) runs for 2h 50m."),
    ("Who is in Heat?", "Heat (1995) stars Al Pacino, Robert De Niro and Val Kilmer."),
    ("When did Heat come out?", "Heat came out in 1995."),
])
def test_facts(question, expected):
    assert answers.fact(question, HEAT) == expected


def test_reasons_and_notes():
    assert "shares with Inception" in reply("films like Inception")
    assert "I ignored the runtime" in reply("Tarantino films under 60 minutes")
    assert "Not sure" in reply("python list comprehension syntax")


def test_nothing_found():
    assert reply("mortgage rates") == answers.NOTHING_FOUND
    assert reply("recommend a movie") == answers.NOTHING_TO_SEARCH


def test_llm_sees_only_retrieved_films_and_cannot_cite_others():
    class Llm:
        def complete(self, system, user):
            self.user = user
            return "Try Groundhog Day [1] or Titanic [42]."

    llm = Llm()
    assert reply("a man repeats the same day in a small town", llm) == "Try Groundhog Day [1] or Titanic."
    assert "Groundhog Day (1993)" in llm.user and "Titanic" not in llm.user
