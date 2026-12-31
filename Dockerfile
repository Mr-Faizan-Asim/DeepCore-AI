# The LangGraph RAG API over this repository: docker build -t deepcore-rag . && docker run -p 8000:8000 deepcore-rag
FROM python:3.12-slim

WORKDIR /app
COPY rag_pipeline/requirements.txt rag_pipeline/requirements.txt
COPY langgraph_rag/requirements.txt langgraph_rag/requirements.txt
RUN pip install --no-cache-dir -r langgraph_rag/requirements.txt gunicorn==23.*

COPY . .
RUN python -m langgraph_rag ingest \
    && useradd --create-home --uid 1000 app \
    && chown -R app /app
USER app

# Optional: RAG_LLM_MODEL, RAG_LLM_API_KEY, RAG_LLM_BASE_URL
EXPOSE 8000
# One worker: conversations are kept in that process's memory.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "langgraph_rag.wsgi:app"]
