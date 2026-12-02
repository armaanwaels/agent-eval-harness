"""Slice 6: the offline search and read tools, and which tasks can run offline."""

import dataclasses
from pathlib import Path

import pytest

from agent_eval_harness.corpora import load_docs, load_papers, load_web
from agent_eval_harness.energy_data import build_database
from agent_eval_harness.fixture_tools import (
    MAX_K,
    MAX_READ_LENGTH,
    OFFLINE_SOURCES,
    SNIPPET_CHARS,
    ReadArticleTool,
    ReadDocTool,
    SearchDocsTool,
    SearchPapersTool,
    SearchWebTool,
    offline_registry,
    runnable_offline,
)
from agent_eval_harness.tasks import load_task_file
from agent_eval_harness.tools import ToolBox, ToolRegistry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TASK_FILE = ROOT / "tasks" / "energy" / "v1.yaml"
ERCOT_URL = "https://www.eia.gov/todayinenergy/detail.php?id=67906"
WIKIPEDIA_TOOLS = {"search_wikipedia", "read_wikipedia"}


@pytest.fixture(scope="module")
def docs():
    return load_docs(DATA / "eia" / "docs")


@pytest.fixture(scope="module")
def articles():
    return load_web(DATA / "eia" / "web_fixture.jsonl")


@pytest.fixture(scope="module")
def papers():
    return load_papers(DATA / "arxiv" / "arxiv_abstracts.jsonl")


@pytest.fixture(scope="module")
def box(docs, articles, papers):
    registry = ToolRegistry()
    for tool in (
        SearchDocsTool(docs),
        ReadDocTool(docs),
        SearchWebTool(articles),
        ReadArticleTool(articles),
        SearchPapersTool(papers),
    ):
        registry.register(tool)
    return ToolBox(registry, registry.names())


def call(box, name, **arguments):
    record = box.call(name, arguments)
    return record


def ok(box, name, **arguments):
    record = call(box, name, **arguments)
    assert record.ok, record.error
    return record.result


def refused(box, name, **arguments):
    record = call(box, name, **arguments)
    assert not record.ok
    assert record.error_kind == "tool_error", record.error
    return record.error


# Specs


def test_tool_names_and_parameters(box):
    specs = {spec["name"]: spec for spec in box.specs()}
    assert set(specs) == {"search_docs", "read_doc", "search_web", "read_article", "search_papers"}
    assert set(specs["search_docs"]["parameters"]) == {"query", "k"}
    assert set(specs["read_doc"]["parameters"]) == {"doc_id", "start", "length"}
    assert set(specs["search_web"]["parameters"]) == {"query", "k"}
    assert set(specs["read_article"]["parameters"]) == {"url"}
    assert set(specs["search_papers"]["parameters"]) == {"query", "k"}
    for spec in specs.values():
        assert spec["description"]
        required = [key for key, p in spec["parameters"].items() if p["required"]]
        assert required in (["query"], ["doc_id"], ["url"])


def test_search_docs_description_lists_the_documents(docs):
    description = SearchDocsTool(docs).description
    for doc_id in docs.docs:
        assert doc_id in description


# search_docs and read_doc


def test_search_docs_finds_the_capacity_factor_page(box):
    result = ok(box, "search_docs", query="nuclear capacity factor")
    ids = [hit["doc_id"] for hit in result["results"]]
    assert "nuclear-us-nuclear-industry" in ids
    assert len(ids) == 4
    for hit in result["results"]:
        assert set(hit) == {"doc_id", "section", "url", "score", "snippet", "truncated"}


def test_search_docs_k(box):
    assert len(ok(box, "search_docs", query="coal", k=1)["results"]) == 1
    assert len(ok(box, "search_docs", query="coal", k=MAX_K)["results"]) == MAX_K


def test_read_doc_returns_a_slice(box, docs):
    full = docs.docs["wind"].text
    result = ok(box, "read_doc", doc_id="wind", start=10, length=50)
    assert result == {
        "doc_id": "wind",
        "title": docs.docs["wind"].title,
        "url": docs.docs["wind"].url,
        "start": 10,
        "total_chars": len(full),
        "text": full[10:60],
    }


def test_read_doc_default_reads_from_the_start(box, docs):
    result = ok(box, "read_doc", doc_id="electricity-energy-storage-for-electricity-generation")
    full = docs.docs["electricity-energy-storage-for-electricity-generation"].text
    assert result["start"] == 0
    assert result["text"] == full[:4000]
    assert result["total_chars"] > 4000


def test_read_doc_past_the_end_is_empty(box, docs):
    total = len(docs.docs["wind"].text)
    assert ok(box, "read_doc", doc_id="wind", start=total + 5)["text"] == ""


def test_read_doc_unknown_id_is_a_tool_error(box):
    message = refused(box, "read_doc", doc_id="no-such-doc")
    assert "no-such-doc" in message and "search_docs" in message


@pytest.mark.parametrize(
    "arguments",
    [
        {"start": -1},
        {"length": 0},
        {"length": MAX_READ_LENGTH + 1},
    ],
)
def test_read_doc_bounds(box, arguments):
    refused(box, "read_doc", doc_id="wind", **arguments)


# search_web and read_article


def test_search_web_finds_the_ercot_article(box):
    result = ok(box, "search_web", query="ERCOT hourly peak load record")
    assert result["results"][0]["url"] == ERCOT_URL
    assert len(result["results"]) == 5
    for hit in result["results"]:
        assert set(hit) == {"title", "url", "date", "score", "snippet", "truncated"}


def test_read_article(box, articles):
    result = ok(box, "read_article", url=ERCOT_URL)
    article = next(a for a in articles if a.url == ERCOT_URL)
    assert result == {"title": article.title, "url": ERCOT_URL, "date": article.date, "text": article.text}
    assert result["date"] == "August 3, 2026"


def test_read_article_only_reads_fixture_urls(box):
    message = refused(box, "read_article", url="https://example.org/")
    assert "search_web" in message


# search_papers


def test_search_papers_finds_perovskite_abstracts(box):
    result = ok(box, "search_papers", query="perovskite solar cell efficiency")
    assert len(result["results"]) == 5
    for hit in result["results"]:
        assert set(hit) == {"id", "title", "url", "published", "authors", "score", "abstract"}
        assert "perovskite" in (hit["title"] + hit["abstract"]).lower()


# Shared search behaviour


SEARCHES = [
    ("search_docs", "natural gas uses"),
    ("search_web", "solar generation natural gas"),
    ("search_papers", "battery storage grid"),
]


@pytest.mark.parametrize("name, query", SEARCHES)
def test_results_are_best_first_and_repeatable(box, docs, articles, papers, name, query):
    first = ok(box, name, query=query, k=MAX_K)["results"]
    scores = [hit["score"] for hit in first]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)
    fresh = {
        "search_docs": SearchDocsTool(docs),
        "search_web": SearchWebTool(articles),
        "search_papers": SearchPapersTool(papers),
    }[name]
    assert fresh.run(query=query, k=MAX_K)["results"] == first


@pytest.mark.parametrize("name, query", SEARCHES[:2])
def test_snippets_are_capped(box, name, query):
    for hit in ok(box, name, query=query, k=MAX_K)["results"]:
        assert len(hit["snippet"]) <= SNIPPET_CHARS
        if hit["truncated"]:
            assert len(hit["snippet"]) == SNIPPET_CHARS


def test_snippets_are_the_start_of_the_source_text(box, docs, articles):
    texts = {(p.doc_id, p.section): p.text for p in docs.passages}
    for hit in ok(box, "search_docs", query="natural gas uses", k=MAX_K)["results"]:
        assert hit["snippet"] == texts[(hit["doc_id"], hit["section"])][:SNIPPET_CHARS]
    by_url = {a.url: a.text for a in articles}
    for hit in ok(box, "search_web", query="ERCOT", k=MAX_K)["results"]:
        assert hit["snippet"] == by_url[hit["url"]][:SNIPPET_CHARS]


@pytest.mark.parametrize("name, query", SEARCHES)
def test_scores_are_rounded_to_4_places(box, name, query):
    for hit in ok(box, name, query=query, k=MAX_K)["results"]:
        assert hit["score"] == round(hit["score"], 4)
        assert len(repr(hit["score"]).split(".")[1]) <= 4


def test_long_web_articles_are_truncated_in_search(box):
    hits = ok(box, "search_web", query="ERCOT", k=MAX_K)["results"]
    assert any(hit["truncated"] for hit in hits)


@pytest.mark.parametrize("name", ["search_docs", "search_web", "search_papers"])
@pytest.mark.parametrize("k", [0, MAX_K + 1, -3])
def test_k_out_of_range_is_a_tool_error(box, name, k):
    refused(box, name, query="wind", k=k)


@pytest.mark.parametrize("name", ["search_docs", "search_web", "search_papers"])
def test_query_with_no_searchable_words_is_a_tool_error(box, name):
    assert "words" in refused(box, name, query="what is the")


@pytest.mark.parametrize("name", ["search_docs", "search_web", "search_papers"])
def test_no_match_is_an_empty_list(box, name):
    assert ok(box, name, query="zzzqqqxxv")["results"] == []


# Which tasks can run offline


@pytest.fixture(scope="module")
def energy_tasks():
    return load_task_file(TASK_FILE).tasks


def test_offline_sources():
    assert OFFLINE_SOURCES == ("sql", "docs", "web", "arxiv")


def test_wikipedia_tasks_are_not_runnable_offline(energy_tasks):
    blocked = [t.id for t in energy_tasks if not runnable_offline(t)]
    tagged = [t.id for t in energy_tasks if "source:wikipedia" in t.tags]
    assert len(tagged) == 4
    assert blocked == tagged
    assert len(energy_tasks) - len(blocked) == 28


def test_unknown_source_tag_is_not_runnable_offline(energy_tasks):
    task = energy_tasks[0]
    assert runnable_offline(task)
    assert not runnable_offline(dataclasses.replace(task, tags=task.tags + ("source:satellite",)))
    assert runnable_offline(dataclasses.replace(task, tags=()))
    assert runnable_offline(dataclasses.replace(task, tags=("topic:nuclear",)))


def test_offline_registry_covers_every_runnable_task(tmp_path, energy_tasks):
    db = tmp_path / "energy.sqlite"
    build_database(DATA / "energy" / "owid_energy.csv", db)
    registry = offline_registry(DATA, db)
    assert registry.names() == ("read_article", "read_doc", "run_sql", "search_docs", "search_papers", "search_web")
    for task in energy_tasks:
        missing = set(registry.unknown_tools(task))
        if runnable_offline(task):
            assert missing == set(), task.id
        else:
            assert missing and missing <= WIKIPEDIA_TOOLS, task.id
