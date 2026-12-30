# PlotFinder

Find a film from a half-remembered plot, or say what you feel like watching. PlotFinder is a
conversational film search and recommender built on this repository's [`rag_pipeline`](../rag_pipeline).

```
> films like Inception under 2 hours
1. Eternal Sunshine of the Spotless Mind (2004), 1h 48m, drama, romance, science fiction
   After a painful breakup a couple pay a clinic to erase each other from their minds. ... (shares with Inception: memory, subconscious)

> who directed the first one?
Eternal Sunshine of the Spotless Mind (2004) was directed by Michel Gondry.
```

## Quick start

From the root of the repository:

```bash
pip install -r rag_pipeline/requirements.txt
python -m plotfinder serve      # web app on http://127.0.0.1:8000
python -m plotfinder chat       # or in the terminal
```

No API key, GPU or model download is needed.

## What it understands

| You say | It does |
|---|---|
| "the one where a guy keeps reliving the same day" | searches plots |
| "scary 80s films under 2 hours, not with Jack Nicholson" | filters by genre, years, runtime and people |
| "something like Alien but not horror" | finds similar films |
| "something shorter", "more", "but from the 90s" | builds on the last request |
| "who directed the second one?" | answers from the film's record |

Suggestions come with a reason taken from the data. When nothing fits, it says which filter it dropped.
When only a little of the description matched, it says it is guessing.

## A bigger catalogue

103 films are built in, with plot summaries written for this project. For about 4,800 films, download the
[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle and run:

```bash
python -m plotfinder import-tmdb tmdb_5000_movies.csv tmdb_5000_credits.csv films.jsonl
python -m plotfinder --catalogue films.jsonl serve
```

Ratings with few votes are pulled toward the average, so a film with a single 10/10 does not come first.

## Answers written by an LLM

Set `RAG_LLM_MODEL`, and `RAG_LLM_BASE_URL` or `RAG_LLM_API_KEY` if needed, as described in the
[RAG pipeline README](../rag_pipeline/README.md#written-answers-with-an-llm). The model is told to
recommend only films that were found.

## How it works

1. `query.py` turns the request into filters, a reference film and search text, using rules.
2. `search.py` ranks films with BM25 plus vector similarity, applies the filters and keeps the list varied
   with maximal marginal relevance. `synonyms.py` links everyday words such as "dad" and "father".
3. `conversation.py` resolves follow-ups.
4. `answers.py` writes the reply. Facts are read from the catalogue, never generated.
5. `web.py` serves the page and a stateless API: `POST /api/chat {"messages": ["scary films", "newer"]}`.

## Evaluation

`python -m plotfinder eval` scores plot search on `eval/queries.json`, written before the search code.
Settings were chosen on `dev`, and `test` was run once at the end.

| Split | Queries | Right film first | In the top 5 | Off-topic not answered confidently |
|---|---|---|---|---|
| dev | 24 | 0.79 | 0.92 | 4/4 |
| test | 24 | **0.88** | **0.96** | 2/4 |

Read these with care: the sets are small, the catalogue has 103 films, and the same author wrote the
summaries and the queries. Expect lower scores on 4,800 films.

Known limits:

- An off-topic question that shares a word with a plot can get a film suggestion.
- A decade in a description is read as a release date, so "travels back to the fifties" looks for films
  made in the 1950s.
- The TMDB importer is tested on a small sample in the dataset's format, not on the full download.
- The web server is Flask's development server. Use a production server before putting it online.

## Tests

```bash
python -m pytest plotfinder/tests rag_pipeline/tests
```
