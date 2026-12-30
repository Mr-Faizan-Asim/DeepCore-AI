import csv
import json

from plotfinder import tmdb
from plotfinder.conversation import Conversation
from plotfinder.search import FilmSearch


def named(*names):
    return json.dumps([{"id": i, "name": name} for i, name in enumerate(names)])


def movie(id, title, date, runtime, overview, genres, average, count):
    return dict(id=id, title=title, release_date=date, runtime=runtime, overview=overview,
                genres=named(*genres), keywords=named("test"), vote_average=average, vote_count=count)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_import(tmp_path):
    movies = write(tmp_path / "movies.csv", [
        movie("1", "Known", "2004-05-01", "101.0", "A baker opens a shop,\nthen a rival arrives.", ["Comedy", "Foreign"], "7.5", "9000"),
        movie("2", "One Vote", "2005-01-01", "90", "A baker finds a rare recipe.", ["Comedy"], "10", "1"),
        movie("3", "No Date", "", "90", "Lost.", ["Drama"], "5", "10"),
        movie("4", "No Plot", "2001-01-01", "90", "", ["Drama"], "5", "10"),
        movie("5", "No Runtime", "2001-01-01", "0.0", "Something.", ["Drama"], "5", "10"),
    ])
    credits = write(tmp_path / "credits.csv", [dict(
        movie_id="1", title="Known", cast=named("Ann", "Bob", "Cy", "Di", "Ed", "Flo"),
        crew=json.dumps([{"job": "Director", "name": "Gia Lee"}, {"job": "Editor", "name": "Hal"}]),
    )])
    films, skipped = tmdb.read(movies, credits)
    assert [film.title for film in films] == ["Known", "One Vote"] and skipped == 3
    known, one_vote = films
    assert known.directors == ["Gia Lee"] and known.cast == ["Ann", "Bob", "Cy", "Di", "Ed"]
    assert known.genres == ["comedy"] and known.runtime == 101
    assert one_vote.directors == [] and one_vote.rating < 8

    chat = Conversation(FilmSearch(films))
    assert chat.send("who directed it?").results.matches == []
    chat.send("a baker with a rare recipe")
    assert chat.send("who directed the first one?").text == "My catalogue does not say for One Vote (2005)."
