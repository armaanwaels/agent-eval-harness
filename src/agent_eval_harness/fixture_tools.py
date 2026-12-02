"""The offline tools: search and read the committed text fixtures.

Five tools, named as in `tasks/energy/v1.yaml`:

- `search_docs` and `read_doc`: the 30 EIA "Energy Explained" pages. Search
  ranks page sections.
- `search_web` and `read_article`: the 40 EIA "Today in Energy" articles that
  stand in for web search. Only URLs in the fixture can be read.
- `search_papers`: the 242 arXiv abstracts. The orchestrator used embedding
  search here; this harness uses the same keyword search as the other tools,
  so results never change and no model is needed.

Searches return at most `k` hits, best first, each with its score rounded to
4 places. Search snippets are cut at `SNIPPET_CHARS` characters and say so
with `truncated`; the read tools return the full text.

Four imported tasks name the source `wikipedia`, which needs the live
Wikipedia API. `runnable_offline` decides from a task's `source:` tags, so
the task file does not need a new tag. A snapshot command for those pages is
listed in `AUTOPILOT/RUN_THESE.md`.
"""

from pathlib import Path

from agent_eval_harness.corpora import load_docs, load_papers, load_web
from agent_eval_harness.sql_tool import SqlTool
from agent_eval_harness.text_search import BM25Index, tokenize
from agent_eval_harness.tools import Param, Tool, ToolError, ToolRegistry

OFFLINE_SOURCES = ("sql", "docs", "web", "arxiv")
SNIPPET_CHARS = 1200
MAX_K = 10
DEFAULT_READ_LENGTH = 4000
MAX_READ_LENGTH = 8000


def runnable_offline(task):
    """True when every `source:` tag of the task names a source that exists offline."""
    sources = [tag.split(":", 1)[1] for tag in task.tags if tag.startswith("source:")]
    return all(source in OFFLINE_SOURCES for source in sources)


def _k_param(default):
    return Param("integer", f"How many results, 1 to {MAX_K} (default {default}).", required=False)


def _query_param(what):
    return Param("string", f"Keywords to search the {what} for.")


def _snippet(text):
    return {"snippet": text[:SNIPPET_CHARS], "truncated": len(text) > SNIPPET_CHARS}


class _SearchTool(Tool):
    """Shared search logic. Subclasses call `_build` with one text per item and define `_hit`."""

    default_k = 5

    def _build(self, texts):
        self._index = BM25Index(texts)

    def run(self, query, k=None):
        k = self.default_k if k is None else k
        if not 1 <= k <= MAX_K:
            raise ToolError(f"k must be from 1 to {MAX_K}")
        if not tokenize(query):
            raise ToolError("the query has no searchable words")
        return {"results": [self._hit(i, round(score, 4)) for i, score in self._index.search(query, k)]}


class SearchDocsTool(_SearchTool):
    name = "search_docs"
    default_k = 4
    parameters = {"query": _query_param("EIA reference pages"), "k": _k_param(4)}

    def __init__(self, corpus):
        self._corpus = corpus
        self._passages = corpus.passages
        self._build([f"{p.section} {p.text}" for p in self._passages])
        self.description = (
            "Keyword search over sections of U.S. EIA 'Energy Explained' reference pages. "
            "Returns the best matching sections with a snippet; use read_doc for the full page. "
            f"Pages (doc_id): {', '.join(corpus.docs)}."
        )

    def _hit(self, i, score):
        p = self._passages[i]
        return {"doc_id": p.doc_id, "section": p.section, "url": p.url, "score": score, **_snippet(p.text)}


class ReadDocTool(Tool):
    name = "read_doc"
    description = (
        "Read part of one EIA reference page by doc_id, from a character offset. "
        f"Returns at most {MAX_READ_LENGTH} characters and the page's total length."
    )
    parameters = {
        "doc_id": Param("string", "A doc_id from search_docs."),
        "start": Param("integer", "Character offset to start at (default 0).", required=False),
        "length": Param(
            "integer", f"How many characters, 1 to {MAX_READ_LENGTH} (default {DEFAULT_READ_LENGTH}).", required=False
        ),
    }

    def __init__(self, corpus):
        self._docs = corpus.docs

    def run(self, doc_id, start=0, length=DEFAULT_READ_LENGTH):
        if doc_id not in self._docs:
            raise ToolError(f"there is no page with doc_id {doc_id!r}; search_docs lists the doc_ids")
        if start < 0:
            raise ToolError("start must be 0 or more")
        if not 1 <= length <= MAX_READ_LENGTH:
            raise ToolError(f"length must be from 1 to {MAX_READ_LENGTH}")
        doc = self._docs[doc_id]
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "url": doc.url,
            "start": start,
            "total_chars": len(doc.text),
            "text": doc.text[start : start + length],
        }


class SearchWebTool(_SearchTool):
    name = "search_web"
    parameters = {"query": _query_param("web"), "k": _k_param(5)}
    description = (
        "Search the web for recent energy news. Offline, this searches a fixed set of 40 U.S. EIA "
        "'Today in Energy' articles. Returns snippets; use read_article for the full text."
    )

    def __init__(self, articles):
        self._articles = articles
        self._build([f"{a.title} {a.date}. {a.text}" for a in articles])

    def _hit(self, i, score):
        a = self._articles[i]
        return {"title": a.title, "url": a.url, "date": a.date, "score": score, **_snippet(a.text)}


class ReadArticleTool(Tool):
    name = "read_article"
    description = "Read the full text of an article returned by search_web."
    parameters = {"url": Param("string", "A URL from a search_web result.")}

    def __init__(self, articles):
        self._by_url = {a.url: a for a in articles}

    def run(self, url):
        article = self._by_url.get(url)
        if article is None:
            raise ToolError(f"{url!r} is not available; only URLs returned by search_web can be read")
        return {"title": article.title, "url": article.url, "date": article.date, "text": article.text}


class SearchPapersTool(_SearchTool):
    name = "search_papers"
    parameters = {"query": _query_param("research abstracts"), "k": _k_param(5)}
    description = (
        "Keyword search over 242 arXiv research abstracts on solar, wind, storage, hydrogen, "
        "nuclear and power grids. Returns the full abstract of each hit."
    )

    def __init__(self, papers):
        self._papers = papers
        self._build([f"{p.title} {p.summary}" for p in papers])

    def _hit(self, i, score):
        p = self._papers[i]
        return {
            "id": p.id,
            "title": p.title,
            "url": p.url,
            "published": p.published,
            "authors": list(p.authors),
            "score": score,
            "abstract": p.summary,
        }


def offline_registry(data_dir, db_path):
    """A registry with `run_sql` and the five fixture tools, built from the committed data."""
    data_dir = Path(data_dir)
    docs = load_docs(data_dir / "eia" / "docs")
    articles = load_web(data_dir / "eia" / "web_fixture.jsonl")
    papers = load_papers(data_dir / "arxiv" / "arxiv_abstracts.jsonl")
    registry = ToolRegistry()
    for tool in (
        SqlTool(db_path),
        SearchDocsTool(docs),
        ReadDocTool(docs),
        SearchWebTool(articles),
        ReadArticleTool(articles),
        SearchPapersTool(papers),
    ):
        registry.register(tool)
    return registry
