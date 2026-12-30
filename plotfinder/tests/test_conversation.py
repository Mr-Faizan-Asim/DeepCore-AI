import pytest

from plotfinder import answers, catalogue
from plotfinder.conversation import Conversation
from plotfinder.search import FilmSearch

SEARCH = FilmSearch(catalogue.load())


@pytest.fixture
def chat():
    return Conversation(SEARCH)


def films(reply):
    return [match.film for match in reply.results.matches]


def test_more_never_repeats(chat):
    seen = [f.label for f in films(chat.send("funny films"))]
    for _ in range(2):
        seen += [f.label for f in films(chat.send("show me more please"))]
    assert len(seen) == len(set(seen)) == 15


def test_refining_keeps_the_earlier_request(chat):
    chat.send("scary films")
    result = films(chat.send("but under 2 hours"))
    assert result and all("horror" in f.genres and f.runtime < 120 for f in result)
    result = films(chat.send("not with Sigourney Weaver"))
    assert result and all("Sigourney Weaver" not in f.cast and f.runtime < 120 for f in result)


def test_comparisons(chat):
    top = films(chat.send("films by Steven Spielberg"))[0]
    shorter = films(chat.send("something shorter"))
    assert shorter and all(f.runtime < top.runtime and "Steven Spielberg" in f.directors for f in shorter)


def test_an_impossible_comparison_says_so(chat):
    assert films(chat.send("films by Christopher Nolan"))[0].title == "Dunkirk"  # already his shortest here
    assert "I ignored the runtime" in chat.send("something shorter").text


def test_references_to_earlier_suggestions(chat):
    shown = films(chat.send("90s crime films"))
    assert chat.send("who directed the second one?").text.startswith(shown[1].label)
    assert chat.send("how long is it?").text.startswith(shown[0].label)
    assert chat.send("more like number 3").query.similar_to == shown[2]


def test_a_new_request_starts_fresh(chat):
    chat.send("scary films from the 70s")
    reply = chat.send("animated films about friendship")
    assert reply.query.filters.min_year is None and "horror" not in reply.query.filters.genres


def test_a_dead_end_keeps_the_context(chat):
    shown = films(chat.send("films by Spielberg"))
    assert films(chat.send("mortgage rates")) == []
    assert chat.send("tell me about the first one").text.startswith(shown[0].label)


def test_reference_that_does_not_exist(chat):
    chat.send("top 2 horror films")
    assert chat.send("who directed the fifth one?").results is not None


def test_first_message_can_look_like_a_refinement(chat):
    assert films(chat.send("without any horror, a film about space"))


def test_running_out_does_not_loosen_the_request(chat):
    chat.send("scary films from the 80s")
    reply = chat.send("more")
    assert films(reply) == [] and reply.text == answers.NOTHING_MORE
