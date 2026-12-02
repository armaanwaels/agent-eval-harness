"""The text fixtures behind the offline search tools, checked before use.

Three snapshots, each an unchanged copy from armaanwaels/multi-agent-research-orchestrator
at commit fdb7aeb (see `data/eia/README.md` and `data/arxiv/README.md`):

- `data/eia/docs/`: 30 EIA "Energy Explained" pages as markdown, with a
  `SHA256SUMS` file listing each page's hash.
- `data/eia/web_fixture.jsonl`: 40 EIA "Today in Energy" articles, the
  offline stand-in for web search.
- `data/arxiv/arxiv_abstracts.jsonl`: 242 arXiv abstracts.

Every loader checks the pinned sha256 first and then the shape of every
record, and raises `CorpusError` on the first problem. The hashes are
parameters only so the tests can check the shape rules on small files.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

EIA_DOCS_SUMS_SHA256 = "1e0c4fba5e89d4732f98ab774e3824d1209f8484739a93747f9e465a337d3164"
WEB_FIXTURE_SHA256 = "9acef83fbe7057b62fb2e52a7e860593c31929f428d55f4b3f8303bb1ceb2f42"
ARXIV_SHA256 = "0cc6b01d02be47852de5668fdac3340cf8d308869e16079f4f6ac2ee4de9b7c5"

SUMS_FILE = "SHA256SUMS"
_SUMS_LINE = re.compile(r"([0-9a-f]{64})  ([A-Za-z0-9._-]+\.md)")
_SOURCE_LINE = re.compile(r"Source: (https://\S+) \(.+\)")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

WEB_KEYS = ("title", "url", "date", "text")
PAPER_KEYS = ("id", "title", "summary", "published", "authors", "url", "query")


class CorpusError(ValueError):
    """A fixture file is changed, missing, or not in the expected shape."""


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class Passage:
    """One section of a doc: the unit that search_docs ranks."""

    doc_id: str
    section: str
    url: str
    text: str


@dataclass(frozen=True)
class DocCorpus:
    docs: dict
    passages: tuple


@dataclass(frozen=True)
class Article:
    title: str
    url: str
    date: str
    text: str


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    summary: str
    published: str
    authors: tuple
    url: str
    query: str


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _check_hash(path, data, expected):
    got = _sha256(data)
    if got != expected:
        raise CorpusError(f"{path}: sha256 is {got}, expected {expected}")


def _text(path, data):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CorpusError(f"{path}: not valid UTF-8 ({error.reason} at byte {error.start})") from None


# EIA docs


def _read_sums(folder, sums_sha256):
    path = Path(folder) / SUMS_FILE
    if not path.is_file():
        raise CorpusError(f"{path}: missing")
    data = path.read_bytes()
    _check_hash(path, data, sums_sha256)
    listed = {}
    for number, line in enumerate(_text(path, data).splitlines(), 1):
        match = _SUMS_LINE.fullmatch(line)
        if not match or match.group(2) in listed:
            raise CorpusError(f"{path}: line {number} is not '<sha256>  <name>.md' or repeats a name")
        listed[match.group(2)] = match.group(1)
    return listed


def _sections(body):
    """Split markdown on heading lines into (heading, text) pairs, dropping empty ones."""
    sections, heading, lines = [], "", []
    for line in body.splitlines():
        if line.startswith("#"):
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line.lstrip("#").strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(h, t) for h, t in sections if t]


def _parse_doc(path, text):
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# ") or not lines[0][2:].strip():
        raise CorpusError(f"{path}: the first line must be the title, '# <title>'")
    title = lines[0][2:].strip()
    match = _SOURCE_LINE.fullmatch(lines[2]) if len(lines) > 2 and lines[1] == "" else None
    if not match:
        raise CorpusError(f"{path}: expected a blank line and then 'Source: <https url> (...)' after the title")
    doc = Doc(doc_id=path.stem, title=title, url=match.group(1), text=text)
    passages = [
        Passage(doc.doc_id, f"{title}: {heading}" if heading else title, doc.url, body)
        for heading, body in _sections("\n".join(lines[3:]))
    ]
    if not passages:
        raise CorpusError(f"{path}: the page has no text after its Source line")
    return doc, passages


def load_docs(folder, sums_sha256=EIA_DOCS_SUMS_SHA256):
    """Load the markdown pages listed in SHA256SUMS, after checking every hash."""
    folder = Path(folder)
    listed = _read_sums(folder, sums_sha256)
    present = {p.name for p in folder.glob("*.md")}
    for name in sorted(present - set(listed)):
        raise CorpusError(f"{folder / name}: not listed in {SUMS_FILE}")
    for name in sorted(set(listed) - present):
        raise CorpusError(f"{folder / name}: listed in {SUMS_FILE} but missing")
    docs, passages = {}, []
    for name in sorted(listed):
        path = folder / name
        data = path.read_bytes()
        _check_hash(path, data, listed[name])
        doc, doc_passages = _parse_doc(path, _text(path, data))
        docs[doc.doc_id] = doc
        passages.extend(doc_passages)
    return DocCorpus(docs=docs, passages=tuple(passages))


# JSON lines files


def _rows(path, sha256, keys):
    path = Path(path)
    data = path.read_bytes()
    _check_hash(path, data, sha256)
    rows = []
    for number, line in enumerate(_text(path, data).splitlines(), 1):
        where = f"{path}: line {number}"
        if not line.strip():
            raise CorpusError(f"{where} is empty")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise CorpusError(f"{where} is not valid JSON ({error.msg})") from None
        if not isinstance(row, dict):
            raise CorpusError(f"{where} must be a JSON object")
        unknown = sorted(set(row) - set(keys))
        missing = [key for key in keys if key not in row]
        if unknown or missing:
            raise CorpusError(f"{where}: unknown keys {unknown}, missing keys {missing}")
        rows.append((where, row))
    return rows


def _string(where, row, key):
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(f"{where}: {key!r} must be a non-empty string")
    return value


def _unique(where, value, seen, key):
    if value in seen:
        raise CorpusError(f"{where}: {key} {value!r} is repeated")
    seen.add(value)


def load_web(path, sha256=WEB_FIXTURE_SHA256):
    """Load the web fixture: one article per line, URLs unique."""
    articles, seen = [], set()
    for where, row in _rows(path, sha256, WEB_KEYS):
        article = Article(*(_string(where, row, key) for key in WEB_KEYS))
        _unique(where, article.url, seen, "url")
        articles.append(article)
    return tuple(articles)


def load_papers(path, sha256=ARXIV_SHA256):
    """Load the arXiv abstracts: one paper per line, ids unique."""
    papers, seen = [], set()
    for where, row in _rows(path, sha256, PAPER_KEYS):
        authors = row["authors"]
        if not isinstance(authors, list) or not authors or not all(isinstance(a, str) and a.strip() for a in authors):
            raise CorpusError(f"{where}: 'authors' must be a non-empty list of names")
        fields = {key: _string(where, row, key) for key in PAPER_KEYS if key != "authors"}
        if fields["url"] != f"https://arxiv.org/abs/{fields['id']}":
            raise CorpusError(f"{where}: 'url' must be https://arxiv.org/abs/<id>")
        if not _DATE.fullmatch(fields["published"]):
            raise CorpusError(f"{where}: 'published' must be a YYYY-MM-DD date")
        _unique(where, fields["id"], seen, "id")
        papers.append(Paper(authors=tuple(authors), **fields))
    return tuple(papers)
