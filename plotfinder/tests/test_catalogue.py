import pytest

from plotfinder import catalogue
from plotfinder.models import Film


def test_built_in_catalogue_is_valid_and_unique():
    films = catalogue.load()
    assert len(films) > 100
    assert len({(film.title, film.year) for film in films}) == len(films)
    assert all(film.directors and film.cast and film.genres and film.keywords for film in films)


def test_round_trip(tmp_path):
    films = catalogue.load()
    catalogue.save(films, tmp_path / "copy.jsonl")
    assert catalogue.load(tmp_path / "copy.jsonl") == films


def test_errors_name_the_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"title": "X"}\n')
    with pytest.raises(ValueError, match="line 1"):
        catalogue.load(path)


@pytest.mark.parametrize("change", [{"year": 12}, {"runtime": 0}, {"genres": ["sci-fi"]}, {"plot": " "}])
def test_impossible_records_are_rejected(change):
    valid = dict(title="X", year=2000, directors=[], cast=[], genres=["drama"], runtime=90, plot="A plot.")
    with pytest.raises(ValueError):
        Film(**(valid | change))
