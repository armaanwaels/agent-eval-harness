"""Slice 6: the EIA docs, the web fixture and the arXiv abstracts, pinned by hash."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from agent_eval_harness.corpora import (
    ARXIV_SHA256,
    EIA_DOCS_SUMS_SHA256,
    WEB_FIXTURE_SHA256,
    CorpusError,
    load_docs,
    load_papers,
    load_web,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "eia" / "docs"
WEB = ROOT / "data" / "eia" / "web_fixture.jsonl"
PAPERS = ROOT / "data" / "arxiv" / "arxiv_abstracts.jsonl"
EIA_README = ROOT / "data" / "eia" / "README.md"
ARXIV_README = ROOT / "data" / "arxiv" / "README.md"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def copy_docs(tmp_path):
    folder = tmp_path / "docs"
    shutil.copytree(DOCS, folder)
    return folder


def rewrite_sums(folder):
    """Recompute SHA256SUMS after a deliberate change and return its hash."""
    lines = [f"{sha(p)}  {p.name}\n" for p in sorted(folder.glob("*.md"))]
    (folder / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return sha(folder / "SHA256SUMS")


WEB_ROW = {"title": "A title", "url": "https://example.org/a", "date": "May 1, 2026", "text": "Some text."}
PAPER_ROW = {
    "id": "2001.00001v1",
    "title": "A paper",
    "summary": "An abstract.",
    "published": "2020-01-01",
    "authors": ["A. Author"],
    "url": "https://arxiv.org/abs/2001.00001v1",
    "query": "a query",
}


# The committed snapshots


def test_pinned_hashes_match_the_committed_files():
    assert sha(DOCS / "SHA256SUMS") == EIA_DOCS_SUMS_SHA256
    assert sha(WEB) == WEB_FIXTURE_SHA256
    assert sha(PAPERS) == ARXIV_SHA256


def test_readmes_state_the_pinned_hashes():
    eia = EIA_README.read_text(encoding="utf-8")
    assert EIA_DOCS_SUMS_SHA256 in eia and WEB_FIXTURE_SHA256 in eia
    assert ARXIV_SHA256 in ARXIV_README.read_text(encoding="utf-8")


def test_gitattributes_keeps_the_snapshot_bytes():
    lines = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    for pattern in ("data/eia/docs/* -text", "data/eia/*.jsonl -text", "data/arxiv/*.jsonl -text"):
        assert pattern in lines


def test_committed_docs_load():
    corpus = load_docs(DOCS)
    assert len(corpus.docs) == 30
    assert sorted(corpus.docs) == sorted(p.stem for p in DOCS.glob("*.md"))
    for doc in corpus.docs.values():
        assert doc.title and not doc.title.startswith("#")
        assert doc.url.startswith("https://www.eia.gov/energyexplained/")
    assert len(corpus.passages) > len(corpus.docs)
    for passage in corpus.passages:
        assert passage.text.strip()
        assert passage.section.startswith(corpus.docs[passage.doc_id].title)
        assert not passage.text.startswith("Source: https://www.eia.gov/energyexplained/")


def test_committed_web_fixture_loads():
    articles = load_web(WEB)
    assert len(articles) == 40
    assert len({a.url for a in articles}) == 40
    assert all(a.url.startswith("https://www.eia.gov/todayinenergy/") for a in articles)


def test_committed_abstracts_load():
    papers = load_papers(PAPERS)
    assert len(papers) == 242
    assert len({p.id for p in papers}) == 242
    assert all(p.url == f"https://arxiv.org/abs/{p.id}" for p in papers)


# Docs folder: hash and shape checks


def test_changed_doc_is_refused(tmp_path):
    folder = copy_docs(tmp_path)
    path = folder / "solar.md"
    path.write_bytes(path.read_bytes() + b"\nextra\n")
    with pytest.raises(CorpusError, match="solar.md"):
        load_docs(folder)


def test_changed_sums_file_is_refused(tmp_path):
    folder = copy_docs(tmp_path)
    with (folder / "SHA256SUMS").open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(CorpusError, match="SHA256SUMS"):
        load_docs(folder)


def test_extra_doc_is_refused(tmp_path):
    folder = copy_docs(tmp_path)
    shutil.copy(folder / "solar.md", folder / "solar-copy.md")
    with pytest.raises(CorpusError, match="solar-copy.md"):
        load_docs(folder)


def test_missing_doc_is_refused(tmp_path):
    folder = copy_docs(tmp_path)
    (folder / "wind.md").unlink()
    with pytest.raises(CorpusError, match="wind.md"):
        load_docs(folder)


@pytest.mark.parametrize(
    "text, message",
    [
        ("Solar explained\n\nSource: https://www.eia.gov/x/ (EIA)\n\nBody\n", "title"),
        ("# Solar explained\nSource: https://www.eia.gov/x/ (EIA)\n\nBody\n", "Source"),
        ("# Solar explained\n\nNo source line\n\nBody\n", "Source"),
        ("# Solar explained\n\nSource: https://www.eia.gov/x/ (EIA)\n", "no text"),
    ],
)
def test_doc_header_must_have_title_and_source(tmp_path, text, message):
    folder = copy_docs(tmp_path)
    (folder / "solar.md").write_text(text, encoding="utf-8")
    with pytest.raises(CorpusError, match=message):
        load_docs(folder, sums_sha256=rewrite_sums(folder))


def test_doc_must_be_utf8(tmp_path):
    folder = copy_docs(tmp_path)
    (folder / "solar.md").write_bytes(b"# Solar\n\nSource: https://www.eia.gov/x/ (EIA)\n\n\xff\n")
    with pytest.raises(CorpusError, match="UTF-8"):
        load_docs(folder, sums_sha256=rewrite_sums(folder))


def test_sections_skip_only_the_own_source_line(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "demo.md").write_text(
        "# Demo explained\n\nSource: https://www.eia.gov/demo/ (EIA)\n\n"
        "Intro text.\n\n## Part one\n\nSource: NASA\n\nPhoto credit first, then text.\n\n## Empty\n\n",
        encoding="utf-8",
    )
    corpus = load_docs(folder, sums_sha256=rewrite_sums(folder))
    assert [(p.section, p.text) for p in corpus.passages] == [
        ("Demo explained", "Intro text."),
        ("Demo explained: Part one", "Source: NASA\n\nPhoto credit first, then text."),
    ]
    assert corpus.docs["demo"].url == "https://www.eia.gov/demo/"


# JSON lines files: hash and shape checks


def test_wrong_hash_is_refused(tmp_path):
    path = write_lines(tmp_path / "web.jsonl", [WEB_ROW])
    with pytest.raises(CorpusError, match="sha256"):
        load_web(path)
    with pytest.raises(CorpusError, match="sha256"):
        load_papers(write_lines(tmp_path / "p.jsonl", [PAPER_ROW]))


def test_small_valid_files_load_with_their_own_hash(tmp_path):
    web = write_lines(tmp_path / "web.jsonl", [WEB_ROW])
    assert load_web(web, sha256=sha(web))[0].title == "A title"
    papers = write_lines(tmp_path / "p.jsonl", [PAPER_ROW])
    assert load_papers(papers, sha256=sha(papers))[0].authors == ("A. Author",)


@pytest.mark.parametrize(
    "rows, message",
    [
        ([{**WEB_ROW, "extra": "x"}], "unknown"),
        ([{k: v for k, v in WEB_ROW.items() if k != "date"}], "missing"),
        ([{**WEB_ROW, "title": ""}], "title"),
        ([{**WEB_ROW, "text": 3}], "text"),
        ([WEB_ROW, WEB_ROW], "repeated"),
        (["not an object"], "object"),
    ],
)
def test_web_rows_are_checked(tmp_path, rows, message):
    path = write_lines(tmp_path / "web.jsonl", rows)
    with pytest.raises(CorpusError, match=message):
        load_web(path, sha256=sha(path))


@pytest.mark.parametrize("text, message", [("{not json\n", "JSON"), ("\n", "empty")])
def test_bad_lines_are_refused(tmp_path, text, message):
    path = tmp_path / "web.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(CorpusError, match=message):
        load_web(path, sha256=sha(path))


@pytest.mark.parametrize(
    "rows, message",
    [
        ([{**PAPER_ROW, "authors": "A. Author"}], "authors"),
        ([{**PAPER_ROW, "authors": []}], "authors"),
        ([{**PAPER_ROW, "url": "https://arxiv.org/abs/other"}], "url"),
        ([{**PAPER_ROW, "published": "Jan 2020"}], "published"),
        ([PAPER_ROW, PAPER_ROW], "repeated"),
    ],
)
def test_paper_rows_are_checked(tmp_path, rows, message):
    path = write_lines(tmp_path / "p.jsonl", rows)
    with pytest.raises(CorpusError, match=message):
        load_papers(path, sha256=sha(path))
