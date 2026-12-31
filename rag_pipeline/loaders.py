"""Turn repository files into sections of text.

Supported: Jupyter notebooks (including ones saved without an extension), Python,
Markdown, plain text, CSV (a short preview) and PDF when `pypdf` is installed.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".ipynb_checkpoints", "rag_pipeline", "langgraph_rag"}
TEXT_SUFFIXES = {".md", ".txt", ".py", ".csv", ".ipynb", ".pdf", ""}
MAX_OUTPUT_CHARS = 2000  # per output
CSV_PREVIEW_LINES = 15

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_HTML = re.compile(r"<style.*?</style>|<[^>\n]{1,400}>", re.S)
_PROGRESS = re.compile(r"\d+%\||[━█]{3,}|\?B/s|it/s\]")


@dataclass
class Section:
    source: str    # path relative to the corpus root
    location: str  # e.g. "cell 12", "page 3"
    heading: str   # nearest heading above the text
    text: str


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in SKIP_DIRS or part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in TEXT_SUFFIXES:
            yield path


def load_file(path: Path, root: Path) -> list[Section]:
    source = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, source)
    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".ipynb" or (suffix == "" and raw.lstrip().startswith("{")):
        return _load_notebook(raw, source)
    if suffix == "":
        return []  # unknown type: LICENSE, Makefile, binaries
    if suffix == ".md":
        return _load_markdown(raw, source)
    if suffix == ".csv":
        raw = "\n".join(raw.splitlines()[:CSV_PREVIEW_LINES])
    return [Section(source, "file", "", raw)] if raw.strip() else []


def _clean_html(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _HTML.sub(" ", text)).strip()


def _heading_in(text: str) -> str | None:
    match = re.search(r"^\s*#{1,6}\s+(.+?)\s*$", text, re.M)
    return re.sub(r"[*`#]", "", match.group(1)).strip() if match else None


def _output_text(cell: dict) -> str:
    pieces = []
    for output in cell.get("outputs", []):
        text = output.get("text") or output.get("data", {}).get("text/plain") or ""
        text = _ANSI.sub("", "".join(text))
        lines = [ln for ln in text.splitlines() if ln.strip() and not _PROGRESS.search(ln)]
        text = "\n".join(lines)
        if not text or text.startswith(("<Figure", "<IPython", "<Axes")):
            continue
        if len(text) > MAX_OUTPUT_CHARS:  # keep both ends, final metrics are usually last
            half = MAX_OUTPUT_CHARS // 2
            text = f"{text[:half]}\n...\n{text[-half:]}"
        pieces.append(text)
    return "\n".join(pieces)


def _load_notebook(raw: str, source: str) -> list[Section]:
    try:
        cells = json.loads(raw)["cells"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []
    sections, headings, imports, heading = [], [], [], ""
    for number, cell in enumerate(cells, start=1):
        text = "".join(cell.get("source", ""))
        if cell.get("cell_type") == "markdown":
            text = _clean_html(text)
            found = _heading_in(text)
            if found:
                heading = found
                headings.append(found)
        else:
            imports += re.findall(r"^\s*(?:from|import)\s+([\w.]+)", text, re.M)
            output = _output_text(cell)
            if output:
                text += f"\n\nOutput:\n{output}"
        if text.strip():
            sections.append(Section(source, f"cell {number}", heading, text))
    # An overview section answers "which notebook covers X" questions.
    overview = [f"Notebook {source}"]
    if headings:
        overview.append("Topics: " + "; ".join(dict.fromkeys(headings)))
    if imports:
        overview.append("Libraries: " + ", ".join(dict.fromkeys(imports)))
    return [Section(source, "overview", "", "\n".join(overview)[:1200])] + sections


def _load_markdown(raw: str, source: str) -> list[Section]:
    sections, heading, buffer, in_code = [], "", [], False

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            sections.append(Section(source, f"section {len(sections) + 1}", heading, body))
        buffer.clear()

    for line in raw.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"#{1,6}\s", line):
            flush()
            heading = line.lstrip("#").strip()
        buffer.append(line)
    flush()
    return sections


def _load_pdf(path: Path, source: str) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError:
        print(f"Skipping {source}: run `pip install pypdf` to index PDF files")
        return []
    pages = (page.extract_text() or "" for page in PdfReader(path).pages)
    return [Section(source, f"page {n}", "", text) for n, text in enumerate(pages, 1) if text.strip()]
