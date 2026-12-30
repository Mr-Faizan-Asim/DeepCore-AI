import pytest

from plotfinder import catalogue
from plotfinder.query import Filters, QueryParser

PARSER = QueryParser(catalogue.load())


def parse(text):
    return PARSER.parse(text)


@pytest.mark.parametrize("text, years", [
    ("90s thrillers", (1990, 1999)),
    ("comedies from the 1980s", (1980, 1989)),
    ("films from the eighties", (1980, 1989)),
    ("something from the 2010s", (2010, 2019)),
    ("horror before 1980", (None, 1979)),
    ("drama after 2010", (2011, None)),
    ("drama since 2010", (2010, None)),
    ("after the 90s", (2000, None)),
    ("between 1990 and 2000", (1990, 2000)),
    ("films from 1994", (1994, 1994)),
    ("a film about 100 soldiers", (None, None)),
])
def test_years(text, years):
    filters = parse(text).filters
    assert (filters.min_year, filters.max_year) == years


@pytest.mark.parametrize("text, runtime", [
    ("under 2 hours", (None, 119)),
    ("less than two and a half hours", (None, 149)),
    ("shorter than 100 minutes", (None, 99)),
    ("at most 90 mins", (None, 90)),
    ("over 3 hours", (181, None)),
    ("no longer than an hour and a half", (None, 90)),
    ("stuck for 15 minutes", (None, None)),
])
def test_runtime(text, runtime):
    filters = parse(text).filters
    assert (filters.min_runtime, filters.max_runtime) == runtime


@pytest.mark.parametrize("text, wanted, unwanted", [
    ("scary sci-fi", {"horror", "science fiction"}, set()),
    ("funny but not romantic", {"comedy"}, {"romance"}),
    ("a thriller, nothing scary", {"thriller"}, {"horror"}),
    ("something animated for kids", {"animation", "family"}, set()),
    ("a family that must stay silent", set(), set()),
    ("Star Wars era space war", set(), set()),
])
def test_genres(text, wanted, unwanted):
    filters = parse(text).filters
    assert (filters.genres, filters.without_genres) == (wanted, unwanted)


@pytest.mark.parametrize("text, people", [
    ("films by Christopher Nolan", [{"Christopher Nolan"}]),
    ("something by nolan", [{"Christopher Nolan"}]),
    ("Tarantino movies", [{"Quentin Tarantino"}]),
    ("with Tom Hanks and Matt Damon", [{"Tom Hanks"}, {"Matt Damon"}]),
    ("alfonso cuaron films", [{"Alfonso Cuarón"}]),
    ("a story set in Phoenix", []),
    ("someone with hope", []),
])
def test_people(text, people):
    assert sorted(map(sorted, parse(text).filters.people)) == sorted(map(sorted, people))


def test_unwanted_people():
    filters = parse("superhero film not by Nolan").filters
    assert filters.without_people == {"Christopher Nolan"} and filters.people == ()


@pytest.mark.parametrize("text, title", [
    ("movies like Inception", "Inception"),
    ("something similar to the matrix", "The Matrix"),
    ("I loved Up, what next?", "Up"),
    ("like Fellowship of the Ring", "The Lord of the Rings: The Fellowship of the Ring"),
    ("films like 1917", "1917"),
])
def test_similar_to(text, title):
    assert parse(text).similar_to.title == title


@pytest.mark.parametrize("text, title", [
    ("Who directed Heat?", "Heat"),
    ("how long is Titanic", "Titanic"),
    ("Amelie", "Amélie"),
])
def test_named_film(text, title):
    query = parse(text)
    assert query.title.title == title and query.similar_to is None


@pytest.mark.parametrize("text", ["a woman and people like her", "a robot heating up", "he grows up alone"])
def test_common_words_are_not_titles(text):
    query = parse(text)
    assert query.similar_to is None and query.title is None


def test_everything_at_once():
    query = parse("Top 3 funny films like Shrek from the 2000s under 100 minutes, not with Eddie Murphy, about fish")
    assert query.similar_to.title == "Shrek" and query.limit == 3 and query.text == "fish"
    assert query.filters == Filters(
        genres=frozenset({"comedy"}), without_people=frozenset({"Eddie Murphy"}),
        min_year=2000, max_year=2009, max_runtime=99,
    )


def test_merge_lets_the_newer_request_win():
    old, new = parse("scary 90s films under 2 hours").filters, parse("not horror, from the 2000s").filters
    merged = old.merge(new)
    assert merged.genres == frozenset() and merged.without_genres == {"horror"}
    assert (merged.min_year, merged.max_year, merged.max_runtime) == (2000, 2009, 119)
