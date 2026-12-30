# DeepCore RAG

Ask questions about the notebooks and scripts in this repository and get answers with sources.

```
$ python -m rag_pipeline ask "Which model was chosen as champion for predictive maintenance and what was its total cost?"

[1] print(f'  Only {rf_metrics["fn"]} missed failures (vs {svm_metrics["fn"]} SVM, {ridge_metrics["fn"]} Ridge)')
    Output:
    Champion Model: Random Forest
      Lowest total cost: £1,830
```

## Quick start

Run these from the root of the repository:

```bash
pip install -r rag_pipeline/requirements.txt
python -m rag_pipeline ingest          # build the index, takes a few seconds
python -m rag_pipeline ask "What learning rate was used to fine-tune BERT on IMDB?"
python -m rag_pipeline ask             # interactive chat
```

No API key, GPU or model download is needed. Run `ingest` again after changing files.

To index another folder: `python -m rag_pipeline ingest --corpus path/to/folder`. Notebooks, Python,
Markdown, text and CSV files are read. PDF works after `pip install pypdf`.

## Written answers with an LLM

Without an LLM the pipeline quotes the most relevant lines. To get written answers, point it at any
OpenAI-compatible endpoint:

```bash
# Local and free, with Ollama
export RAG_LLM_BASE_URL=http://localhost:11434/v1
export RAG_LLM_MODEL=llama3.2

# Or OpenAI
export RAG_LLM_MODEL=your-model-name
export RAG_LLM_API_KEY=your-key
```

The retrieved passages are sent to that endpoint, so use a local model for private files.

## API

```bash
python -m rag_pipeline serve           # http://127.0.0.1:8000
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "Which pretrained model detects tuberculosis?"}'
```

This is Flask's development server. Put it behind a production server and add authentication before
exposing it.

## How it works

1. **Load** (`loaders.py`): notebooks become cells with their headings and printed outputs, so results
   such as accuracy are searchable.
2. **Chunk** (`chunking.py`): about 900 characters with overlap. Small neighbouring cells are merged and
   duplicates dropped.
3. **Embed** (`embedders.py`): TF-IDF with SVD (LSA) by default, or `--embedder minilm` for
   all-MiniLM-L6-v2.
4. **Retrieve** (`index.py`): FAISS vector search plus BM25 keyword search, added together. Words from a
   file's title select the file, the other words select the passage.
5. **Answer** (`generators.py`): quotes or an LLM, with citations. If the passages barely match the
   question, it says so and does not call the LLM.

## Evaluation

`python -m rag_pipeline eval` runs `eval/questions.json`. A hit needs the right file and the passage that
contains the fact. Settings were chosen on `dev` only. `test` was written afterwards and held out.

| Split | Questions | Search | Hit@1 | Hit@5 | Hit@8 | MRR | Off-topic refused |
|---|---|---|---|---|---|---|---|
| dev | 27 | hybrid | 0.52 | 0.70 | 0.81 | 0.59 | 9/10 |
| test | 12 | keyword only | 0.58 | 0.67 | 0.75 | 0.64 | 5/6 |
| test | 12 | vectors only | 0.08 | 0.50 | 0.75 | 0.31 | 5/6 |
| test | 12 | **hybrid** | 0.50 | 0.67 | **0.83** | 0.61 | 5/6 |

The test split is small: one question moves a score by about 8 points.

Known limits:

- LSA only knows words from this repository, so questions phrased very differently from the notebooks
  can miss.
- Quote mode shows at most three short extracts. The fact can be in a retrieved passage without being
  quoted. An LLM sees all eight passages.
- Refusal is based on shared words, so an off-topic question using common words can slip through.
- `minilm` is covered by a test with a stand-in model only. It has not been scored on these questions.

## Tests

```bash
python -m pytest rag_pipeline/tests
```
