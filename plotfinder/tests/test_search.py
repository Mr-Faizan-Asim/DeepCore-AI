import pytest

from plotfinder import catalogue
from plotfinder.query import QueryParser
from plotfinder.search import FilmSearch

FILMS = catalogue.load()
PARSER = QueryParser(FILMS)
SEARCH = FilmSearch(FILMS)


def titles(text, **options):
    return [m.film.title for m in SEARCH.search(PARSER.parse(text), **options).matches]


def test_finds_a_film_from_its_plot():
    assert titles("a man lives the same day again and again")[0] == "Groundhog Day"


def test_filters_always_hold():
    results = SEARCH.search(PARSER.parse("scary films under 2 hours after 2000"), k=10)
    assert len(results.matches) > 1 and results.relaxed == ()
    assert all("horror" in m.film.genres and m.film.runtime < 120 and m.film.year > 2000 for m in results.matches)


def test_similar_films_leave_out_the_original_and_share_something():
    results = SEARCH.search(PARSER.parse("films like Inception"))
    assert "Inception" not in [m.film.title for m in results.matches]
    assert results.matches[0].shared


def test_genre_and_similarity_combine():
    matches = SEARCH.search(PARSER.parse("something like Alien but not horror")).matches
    assert matches and all("horror" not in m.film.genres for m in matches)


def test_impossible_runtime_is_relaxed_and_reported():
    results = SEARCH.search(PARSER.parse("Tarantino films under 60 minutes"))
    assert results.relaxed == ("runtime",)
    assert all("Quentin Tarantino" in m.film.directors for m in results.matches)


def test_genre_is_never_relaxed():
    assert titles("a western with Tom Hanks") == []


@pytest.mark.parametrize("text", ["", "???", "mortgage rates", "recommend a movie"])
def test_nothing_to_go_on(text):
    assert titles(text) == []


def test_limit_and_seen_films():
    first = titles("top 3 films by Spielberg")
    assert len(first) == 3
    seen = frozenset(f.label for f in FILMS if f.title in first)
    assert not set(first) & set(titles("films by Spielberg", seen=seen))


def test_minimum_catalogue():
    assert FilmSearch(FILMS[:3]).search(PARSER.parse("space creature")).matches


def test_weak_matches_are_marked_as_a_guess():
    query = PARSER.parse("python list comprehension syntax")
    assert not SEARCH.search(query).confident
    assert SEARCH.search(PARSER.parse("dinosaurs escape on an island")).confident


def test_everyday_synonyms_are_understood():
    assert titles("a dad looking for his missing fish kid")[0] == "Finding Nemo"
    assert titles("his whole life is a TV show")[0] == "The Truman Show"


def test_not_music_excludes_music_films():
    assert all("music" not in m.film.genres for m in SEARCH.search(PARSER.parse("like Whiplash but not music")).matches)
