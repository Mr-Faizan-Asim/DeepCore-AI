"""The film record used everywhere in PlotFinder."""

from dataclasses import asdict, dataclass, field

GENRES = frozenset(
    """action adventure animation comedy crime documentary drama family fantasy history horror
    music mystery romance sport thriller war western""".split()
) | {"science fiction"}


@dataclass(frozen=True)
class Film:
    title: str
    year: int
    directors: list[str]
    cast: list[str]
    genres: list[str]
    runtime: int  # minutes
    plot: str
    keywords: list[str] = field(default_factory=list)
    rating: float | None = None  # 0 to 10, when the source has one

    def __post_init__(self):
        if not self.title.strip() or not self.plot.strip():
            raise ValueError("A film needs a title and a plot")
        if not 1880 <= self.year <= 2100:
            raise ValueError(f"{self.title}: impossible year {self.year}")
        if self.runtime <= 0:
            raise ValueError(f"{self.title}: impossible runtime {self.runtime}")
        unknown = set(self.genres) - GENRES
        if unknown:
            raise ValueError(f"{self.title}: unknown genres {sorted(unknown)}")

    @property
    def label(self) -> str:
        return f"{self.title} ({self.year})"

    @property
    def people(self) -> list[str]:
        return list(dict.fromkeys(self.directors + self.cast))

    @property
    def search_text(self) -> str:
        """Text used for search. Keywords appear twice because they are the densest signal."""
        keywords = ", ".join(self.keywords)
        return "\n".join([self.title, ", ".join(self.genres), keywords, keywords, self.plot])

    def to_dict(self) -> dict:
        return asdict(self)
