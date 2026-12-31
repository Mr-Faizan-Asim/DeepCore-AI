# langgraph_rag: corrective, conversational RAG with LangGraph

Ask questions about the notebooks and scripts in this repository and get answers with the notebook
cell they came from. The pipeline is a [LangGraph](https://github.com/langchain-ai/langgraph) state
graph. It adds three things to the plain [`rag_pipeline`](../rag_pipeline/README.md) and reuses that
pipeline's hybrid index (FAISS vectors plus BM25):

- **Corrective retrieval.** Each search is graded. An unsure or empty search is retried with a
  rewritten query, and the better search is used.
- **Conversations.** Turns that share a `thread_id` are remembered, so follow-ups such as "what
  accuracy did it reach?" work.
- **Grounding check.** LLM answers that cite nothing, or state a number that is not in the passages,
  are retried. If the retry also fails, the passages are quoted instead.

Everything runs offline by default. Set `RAG_LLM_MODEL` to let an LLM rewrite, grade and answer.

## Quick start

```bash
pip install -r langgraph_rag/requirements.txt
python -m langgraph_rag ingest                     # builds the index, about 3 seconds
python -m langgraph_rag ask --trace "What acuracy did the DNA change decision tree reach?"
python -m langgraph_rag ask                        # a conversation: follow-ups remember the topic
python -m langgraph_rag serve                      # JSON API on http://127.0.0.1:8000
python -m langgraph_rag graph                      # print the graph as a Mermaid diagram
python -m langgraph_rag eval                       # compare with rag_pipeline
```

`--trace` shows the path through the graph and the query that was searched:

```
Steps: contextualize -> retrieve -> grade -> rewrite -> retrieve -> grade -> generate -> check -> remember
Searched for: What accuracy did the DNA change decision tree reach?
```

## The graph

```mermaid
flowchart TD
    start([question]) --> contextualize
    contextualize["contextualize<br/>make a follow-up stand alone"] --> retrieve
    retrieve["retrieve<br/>FAISS + BM25 hybrid search"] --> grade
    grade{grade} -- confident --> generate
    grade -- "unsure or nothing relevant" --> rewrite
    grade -- "out of rewrites" --> generate
    grade -- "out of rewrites, nothing relevant" --> refuse
    rewrite["rewrite query"] -- "new query" --> retrieve
    rewrite -- "nothing new" --> generate
    rewrite -- "nothing new, nothing relevant" --> refuse
    generate --> check{check grounding}
    check -- "uncited or invented number" --> generate
    check -- "grounded, or quote instead" --> remember
    refuse --> remember
    remember["remember<br/>save the turn to the thread"] --> finish([answer + sources])
```

| Node | Without an LLM | With an LLM |
|---|---|---|
| contextualize | A follow-up ("it", "that notebook", "and the...") gets the title of the file the last answer came from. The index scores title words per file, so the title picks the file and the question picks the passage. | The LLM rewrites the follow-up as a standalone question. |
| retrieve | Hybrid search from `rag_pipeline`, 8 passages. | Same. |
| grade | The search is confident when its best passage holds 60% of the query's weighted terms, unsure from 30%, irrelevant below. All passages are kept: the one with the answer often shares few words with the question. | The LLM picks the relevant passages. |
| rewrite | Spells out short forms (lr, TB, SVM), swaps American and British spellings (tumor, tumour), and fixes typos in long words (acuracy). Unknown words with no close match are left alone, so off-topic questions are still refused. | The LLM writes a new query in different words. |
| generate | Quotes the most relevant lines, so nothing can be invented. | The LLM answers from the passages with [n] citations. |
| check | Not needed for quotes. | Every answer must cite a passage, and every number in it must appear in the passages ("97.13%" may match "0.9713"). It gets one retry with the reason, then the passages are quoted. |

The graph state is saved by a LangGraph checkpointer (`InMemorySaver`) under the `thread_id`. Each
turn resets its own fields and appends to `history`.

## Using an LLM

Any OpenAI-compatible endpoint works: OpenAI, Ollama, vLLM, LM Studio and others.

```bash
export RAG_LLM_MODEL=gpt-4o-mini
export RAG_LLM_API_KEY=...
# export RAG_LLM_BASE_URL=http://localhost:11434/v1   # e.g. Ollama
python -m langgraph_rag ask "Which explainability methods are applied to the diabetes neural network?"
```

If the endpoint fails, each step falls back to its offline version and the answer says
`"generator": "extractive (LLM fallback)"`.

## API

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "Which transformer checkpoint does the mental health classifier start from?"}'
# -> {"answer": "...", "found": true, "sources": [...], "steps": [...], "query": "...", "thread_id": "3f2c..."}

curl -s localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "What warmup ratio is configured for it?", "thread_id": "3f2c..."}'

curl -X DELETE localhost:8000/threads/3f2c...    # forget a conversation
curl -s localhost:8000/graph                     # Mermaid diagram
```

Conversations are kept in memory, up to 1,000. After that the oldest is forgotten. The server is
meant for local or private use: anyone who knows a `thread_id` can continue that conversation.

## Docker

```bash
docker build -t deepcore-rag .
docker run -p 8000:8000 deepcore-rag                         # offline
docker run -p 8000:8000 -e RAG_LLM_MODEL=gpt-4o-mini -e RAG_LLM_API_KEY=... deepcore-rag
```

The image builds the index at build time and serves the API with gunicorn. It runs one worker,
because conversations live in that process.

## Evaluation

`python -m langgraph_rag eval` asks the same questions to both pipelines, offline. A hit means the
passages given to the answer step include the right file and the passage that holds the fact.

| Questions | Answerable | rag_pipeline | langgraph_rag | Off-topic refused (both) |
|---|---|---|---|---|
| dev ([rag_pipeline set](../rag_pipeline/eval/questions.json)) | 27 | 0.85 | 0.85 | 9/10 |
| test (held out) | 12 | 0.92 | 0.92 | 5/6 |
| variants: typos, short forms, US spellings | 14 | 0.71 | **0.79** | 6/6 |
| follow-ups, second turn only | 8 | 0.62 | **0.75** with memory, 0.62 without | – |

What this shows: on well-formed questions the graph is no worse than the plain pipeline. It helps
when questions are misspelt, abbreviated or follow on from the last turn, and it still refuses
off-topic questions, including misspelt ones.

Read with care:

- The [variants and follow-ups](eval/questions.json) were written after the rewriter was built, so
  they are not held out. They are also small: one question moves a score by 7 to 13 points.
- Only offline mode is scored. The LLM steps are covered by tests with a scripted stand-in LLM, not
  by measured answer quality.
- Typos are fixed only in words of 7 letters or more and only within one edit (two from 10 letters).
  "desicion" is two edits from "decision" and is not fixed. Looser rules turned "detector" into
  "director" and "boots" into "bool".
- A follow-up that moves to a different notebook ("how are outliers dealt with in that dataset?",
  after a question about another notebook on the same data) is searched in the wrong file.

## Tests

```bash
python -m pytest langgraph_rag/tests
```
