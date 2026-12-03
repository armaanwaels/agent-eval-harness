"""Slice 6a: the Wikipedia snapshot script, its loader and the two offline Wikipedia tools.

Every test here runs offline. The snapshot is made from a stub fetcher that
serves synthetic pages, so no real Wikipedia text is in the tests.
"""

import dataclasses
import io
import json
import urllib.parse
from pathlib import Path

import pytest

from agent_eval_harness.energy_data import build_database
from agent_eval_harness.fixture_tools import (
    OFFLINE_SOURCES,
    ReadWikipediaTool,
    SearchWikipediaTool,
    offline_registry,
    offline_sources,
    runnable_offline,
)
from agent_eval_harness.tasks import load_task_file
from agent_eval_harness.tools import ToolBox, ToolRegistry
from agent_eval_harness.wikipedia import (
    API_URL,
    PAGE_KEYS,
    SNAPSHOT_TITLES,
    SUMS_FILE,
    USER_AGENT,
    SnapshotError,
    load_wikipedia,
    main,
    make_fetcher,
    page_file_name,
    snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TASK_FILE = ROOT / "tasks" / "energy" / "v1.yaml"
TODAY = "2026-12-03"
RIGHTS = {"url": "https://example.org/licence", "text": "Example Licence 1.0"}

# Two small synthetic titles, used where the full title list is not needed.
SMALL = {"t-a": ("Alpha page",), "t-b": ("Beta page", "Alpha page")}


def synthetic_text(title):
    return (
        f"{title} is a synthetic page made for the tests.\n\n"
        f"== History ==\n{title} history mentions turbines and reservoirs.\n\n"
        "== Output ==\nThe output section mentions capacity and megawatts.\n"
    )


class StubWiki:
    """Serves the MediaWiki API answers the snapshot asks for, from synthetic pages."""

    def __init__(self, titles, redirects=None, missing=(), overrides=None):
        self.pages = {}
        for number, title in enumerate(sorted({t for ts in titles.values() for t in ts}), 1):
            self.pages[title] = {
                "pageid": 1000 + number,
                "ns": 0,
                "title": title,
                "extract": synthetic_text(title),
                "revisions": [{"revid": 5000 + number, "parentid": 4000 + number, "timestamp": "2026-11-30T12:00:00Z"}],
                "fullurl": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            }
        self.redirects = dict(redirects or {})
        self.missing = set(missing)
        self.overrides = dict(overrides or {})
        self.calls = []

    def __call__(self, params):
        self.calls.append(dict(params))
        if params.get("meta") == "siteinfo":
            return {"batchcomplete": True, "query": {"rightsinfo": dict(RIGHTS)}}
        requested = params["titles"]
        if requested in self.overrides:
            return self.overrides[requested]
        if requested in self.missing:
            return {"query": {"pages": [{"ns": 0, "title": requested, "missing": True}]}}
        target = self.redirects.get(requested, requested)
        page = json.loads(json.dumps(self.pages[target]))
        answer = {"batchcomplete": True, "query": {"pages": [page]}}
        if target != requested:
            answer["query"]["redirects"] = [{"from": requested, "to": target}]
        return answer


def make_snapshot(folder, titles=SNAPSHOT_TITLES, **stub_options):
    stub = StubWiki(titles, **stub_options)
    snapshot(folder, stub, TODAY, titles=titles)
    return stub


@pytest.fixture(scope="module")
def full_snapshot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("wiki") / "wikipedia"
    make_snapshot(folder)
    return folder


@pytest.fixture(scope="module")
def wiki(full_snapshot):
    return load_wikipedia(full_snapshot)


@pytest.fixture(scope="module")
def box(wiki):
    registry = ToolRegistry()
    registry.register(SearchWikipediaTool(wiki))
    registry.register(ReadWikipediaTool(wiki))
    return ToolBox(registry, registry.names())


@pytest.fixture(scope="module")
def energy_tasks():
    return load_task_file(TASK_FILE).tasks


def ok(box, name, **arguments):
    call = box.call(name, arguments)
    assert call.ok, call.error
    return call.result


def refused(box, name, **arguments):
    call = box.call(name, arguments)
    assert not call.ok and call.error_kind == "tool_error", call
    return call.error


# Which pages, for which tasks


def test_snapshot_titles_cover_exactly_the_wikipedia_tasks(energy_tasks):
    tagged = {t.id for t in energy_tasks if "source:wikipedia" in t.tags}
    assert set(SNAPSHOT_TITLES) == tagged == {"t13-germany-coal", "t14-uk-coal", "t25-capacity-factor", "t28-iceland"}
    for titles in SNAPSHOT_TITLES.values():
        assert titles and len(set(titles)) == len(titles)


def test_page_file_name():
    assert page_file_name("Capacity factor") == "Capacity_factor.json"
    assert page_file_name("Ratcliffe-on-Soar Power Station") == "Ratcliffe-on-Soar_Power_Station.json"
    assert page_file_name("Café (power) / grid") == "Caf_power_grid.json"


# The real fetcher, with a stub opener in place of the network


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetcher_sends_one_get_with_user_agent_and_timeout():
    seen = []

    def opener(request, timeout):
        seen.append((request, timeout))
        return FakeResponse(b'{"query": {"pages": []}}')

    fetch = make_fetcher(opener=opener, timeout=17)
    assert fetch({"action": "query", "titles": "Energy in Iceland"}) == {"query": {"pages": []}}
    (request, timeout), = seen
    assert timeout == 17
    assert request.get_method() == "GET"
    assert request.get_header("User-agent") == USER_AGENT
    url = urllib.parse.urlsplit(request.full_url)
    assert f"{url.scheme}://{url.netloc}{url.path}" == API_URL
    assert urllib.parse.parse_qs(url.query) == {"action": ["query"], "titles": ["Energy in Iceland"]}


def test_fetcher_turns_bad_json_into_snapshot_error():
    fetch = make_fetcher(opener=lambda request, timeout: FakeResponse(b"<html>"))
    with pytest.raises(SnapshotError, match="JSON"):
        fetch({"action": "query"})


# Making the snapshot


def test_snapshot_asks_for_rights_once_and_each_title_once(tmp_path):
    stub = StubWiki(SNAPSHOT_TITLES)
    snapshot(tmp_path / "w", stub, TODAY)
    rights, *pages = stub.calls
    assert rights["meta"] == "siteinfo" and rights["siprop"] == "rightsinfo"
    wanted = sorted({t for ts in SNAPSHOT_TITLES.values() for t in ts})
    assert [call["titles"] for call in pages] == wanted
    for call in pages:
        assert call["format"] == "json" and call["formatversion"] == "2"
        assert call["explaintext"] == "1" and call["redirects"] == "1"
        assert set(call["prop"].split("|")) == {"extracts", "revisions", "info"}
        assert call["rvprop"] == "ids|timestamp" and call["inprop"] == "url"


def test_snapshot_writes_one_file_per_page_and_the_sums(full_snapshot):
    names = sorted(p.name for p in full_snapshot.iterdir())
    pages = sorted({page_file_name(t) for ts in SNAPSHOT_TITLES.values() for t in ts})
    assert names == sorted(pages + [SUMS_FILE])


def test_snapshot_page_record(full_snapshot):
    record = json.loads((full_snapshot / "Capacity_factor.json").read_text(encoding="utf-8"))
    assert tuple(sorted(record)) == tuple(sorted(PAGE_KEYS))
    assert record["title"] == record["requested_title"] == "Capacity factor"
    assert record["url"] == "https://en.wikipedia.org/wiki/Capacity_factor"
    assert record["retrieved"] == TODAY
    assert record["revision_timestamp"] == "2026-11-30T12:00:00Z"
    assert isinstance(record["revision_id"], int) and isinstance(record["pageid"], int)
    assert record["licence"] == {"name": RIGHTS["text"], "url": RIGHTS["url"]}
    assert record["api"] == API_URL
    assert record["tasks"] == ["t25-capacity-factor"]
    assert record["text"] == synthetic_text("Capacity factor")


def test_snapshot_is_byte_for_byte_repeatable(tmp_path):
    make_snapshot(tmp_path / "one", SMALL)
    make_snapshot(tmp_path / "two", SMALL)
    one = {p.name: p.read_bytes() for p in (tmp_path / "one").iterdir()}
    two = {p.name: p.read_bytes() for p in (tmp_path / "two").iterdir()}
    assert one == two


def test_title_used_by_two_tasks_is_fetched_once_and_lists_both(tmp_path):
    stub = make_snapshot(tmp_path / "w", SMALL)
    assert [c["titles"] for c in stub.calls[1:]] == ["Alpha page", "Beta page"]
    record = json.loads((tmp_path / "w" / "Alpha_page.json").read_text(encoding="utf-8"))
    assert record["tasks"] == ["t-a", "t-b"]


def test_redirect_keeps_the_requested_title(tmp_path):
    titles = {"t-a": ("Old name",)}
    stub = StubWiki({"t-a": ("New name",)}, redirects={"Old name": "New name"})
    snapshot(tmp_path / "w", stub, TODAY, titles=titles)
    record = json.loads((tmp_path / "w" / "New_name.json").read_text(encoding="utf-8"))
    assert (record["title"], record["requested_title"]) == ("New name", "Old name")
    assert load_wikipedia(tmp_path / "w", expected_titles=titles).pages["New name"].requested_title == "Old name"


def _page_answer(**changes):
    page = StubWiki({"t": ("Alpha page",)}).pages["Alpha page"]
    page.update(changes)
    return {"query": {"pages": [page]}}


@pytest.mark.parametrize(
    "answer, message",
    [
        ({"error": {"code": "x", "info": "boom"}}, "API error"),
        ({**_page_answer(), "continue": {"excontinue": 1}}, "incomplete"),
        ({"query": {"pages": []}}, "one page"),
        ({"query": {}}, "one page"),
        (_page_answer(ns=2), "not an article"),
        (_page_answer(extract=""), "text"),
        (_page_answer(extract="   \n"), "text"),
        (_page_answer(revisions=[]), "revision"),
        (_page_answer(revisions=[{"revid": True, "timestamp": "2026-11-30T12:00:00Z"}]), "revision"),
        (_page_answer(revisions=[{"revid": 9, "timestamp": "yesterday"}]), "revision"),
        (_page_answer(fullurl="https://evil.example/wiki/Alpha_page"), "url"),
        (_page_answer(pageid="12"), "pageid"),
    ],
)
def test_bad_api_answer_is_refused(tmp_path, answer, message):
    titles = {"t-a": ("Alpha page",)}
    stub = StubWiki(titles, overrides={"Alpha page": answer})
    with pytest.raises(SnapshotError, match=message):
        snapshot(tmp_path / "w", stub, TODAY, titles=titles)
    assert not (tmp_path / "w").exists()


def test_missing_page_is_refused_and_named(tmp_path):
    stub = StubWiki(SMALL, missing={"Beta page"})
    with pytest.raises(SnapshotError, match="'Beta page'"):
        snapshot(tmp_path / "w", stub, TODAY, titles=SMALL)
    assert not (tmp_path / "w").exists()


def test_two_titles_that_land_on_one_page_are_refused(tmp_path):
    titles = {"t-a": ("Alpha page", "Alias")}
    stub = StubWiki({"t-a": ("Alpha page",)}, redirects={"Alias": "Alpha page"})
    with pytest.raises(SnapshotError, match="same page"):
        snapshot(tmp_path / "w", stub, TODAY, titles=titles)


def test_missing_rights_info_is_refused(tmp_path):
    def fetch(params):
        if params.get("meta") == "siteinfo":
            return {"query": {"rightsinfo": {"url": "", "text": "x"}}}
        raise AssertionError("pages must not be fetched without a licence")

    with pytest.raises(SnapshotError, match="licence"):
        snapshot(tmp_path / "w", fetch, TODAY, titles=SMALL)


def test_snapshot_never_writes_into_a_folder_with_files(tmp_path):
    folder = tmp_path / "w"
    folder.mkdir()
    (folder / "keep.txt").write_text("mine")
    stub = StubWiki(SMALL)
    with pytest.raises(SnapshotError, match="not empty"):
        snapshot(folder, stub, TODAY, titles=SMALL)
    assert stub.calls == []
    assert [p.name for p in folder.iterdir()] == ["keep.txt"]


def test_snapshot_into_an_empty_existing_folder_works(tmp_path):
    (tmp_path / "w").mkdir()
    make_snapshot(tmp_path / "w", SMALL)
    assert (tmp_path / "w" / SUMS_FILE).is_file()


@pytest.mark.parametrize("today", ["2026-12-3", "03-12-2026", "", None])
def test_snapshot_needs_an_iso_date(tmp_path, today):
    with pytest.raises(SnapshotError, match="date"):
        snapshot(tmp_path / "w", StubWiki(SMALL), today, titles=SMALL)


# Loading the snapshot


def test_load_full_snapshot(wiki):
    wanted = {t for ts in SNAPSHOT_TITLES.values() for t in ts}
    assert set(wiki.pages) == wanted
    assert wiki.licence == {"name": RIGHTS["text"], "url": RIGHTS["url"]}
    page = wiki.pages["Capacity factor"]
    assert page.revision_id > 0 and page.retrieved == TODAY
    sections = [p.section for p in wiki.passages if p.title == "Capacity factor"]
    assert sections == ["Capacity factor", "Capacity factor: History", "Capacity factor: Output"]


def _edit(folder, name, change):
    path = folder / name
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_bytes((json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def _resum(folder):
    """Rewrite SHA256SUMS so a test reaches the record checks behind the hash check."""
    import hashlib

    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(folder.glob("*.json"))
    ]
    (folder / SUMS_FILE).write_bytes(("\n".join(lines) + "\n").encode())


@pytest.fixture
def small(tmp_path):
    folder = tmp_path / "w"
    make_snapshot(folder, SMALL)
    return folder


def load_small(folder):
    return load_wikipedia(folder, expected_titles=SMALL)


def test_load_small(small):
    assert set(load_small(small).pages) == {"Alpha page", "Beta page"}


def test_changed_page_fails_the_hash_check(small):
    _edit(small, "Alpha_page.json", lambda r: r.update(text="changed"))
    with pytest.raises(SnapshotError, match="sha256"):
        load_small(small)


def test_unlisted_page_is_refused(small):
    (small / "Extra.json").write_bytes((small / "Alpha_page.json").read_bytes())
    with pytest.raises(SnapshotError, match="not listed"):
        load_small(small)


def test_listed_but_missing_page_is_refused(small):
    (small / "Beta_page.json").unlink()
    with pytest.raises(SnapshotError, match="missing"):
        load_small(small)


def test_missing_sums_file_is_refused(small):
    (small / SUMS_FILE).unlink()
    with pytest.raises(SnapshotError, match=SUMS_FILE):
        load_small(small)


def test_bad_sums_line_is_refused(small):
    (small / SUMS_FILE).write_bytes(b"not a sums line\n")
    with pytest.raises(SnapshotError, match="line 1"):
        load_small(small)


def test_title_not_requested_by_any_task_is_missing(small):
    with pytest.raises(SnapshotError, match="Gamma page"):
        load_wikipedia(small, expected_titles={"t-a": ("Alpha page", "Gamma page"), "t-b": ("Beta page",)})


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.update(extra=1), "unknown keys"),
        (lambda r: r.pop("licence"), "missing keys"),
        (lambda r: r.update(revision_id=True), "revision_id"),
        (lambda r: r.update(revision_id=0), "revision_id"),
        (lambda r: r.update(pageid=-3), "pageid"),
        (lambda r: r.update(retrieved="last week"), "retrieved"),
        (lambda r: r.update(revision_timestamp="2026-11-30"), "revision_timestamp"),
        (lambda r: r.update(url="http://en.wikipedia.org/wiki/Alpha_page"), "url"),
        (lambda r: r.update(api="https://example.org/api.php"), "api"),
        (lambda r: r.update(text=""), "text"),
        (lambda r: r.update(licence={"name": "x"}), "licence"),
        (lambda r: r.update(tasks=[]), "tasks"),
        (lambda r: r.update(tasks=["t-a", "t-a"]), "lists tasks"),
        (lambda r: r.update(tasks=["t-a"]), "lists tasks"),
        (lambda r: r.update(tasks=["t-b", "t-a"]), "lists tasks"),
        (lambda r: r.update(title="Other page"), "file name"),
    ],
)
def test_bad_record_is_refused(small, change, message):
    _edit(small, "Alpha_page.json", change)
    _resum(small)
    with pytest.raises(SnapshotError, match=message):
        load_small(small)


def test_record_that_is_not_json_is_refused(small):
    (small / "Alpha_page.json").write_bytes(b"{not json")
    _resum(small)
    with pytest.raises(SnapshotError, match="JSON"):
        load_small(small)


def test_pages_with_different_licences_are_refused(small):
    _edit(small, "Beta_page.json", lambda r: r.update(licence={"name": "Other", "url": "https://example.org/o"}))
    _resum(small)
    with pytest.raises(SnapshotError, match="licence"):
        load_small(small)


# The two tools


def test_search_wikipedia_finds_sections(box):
    results = ok(box, "search_wikipedia", query="Energiewende history turbines")["results"]
    assert results[0]["title"] == "Energiewende"
    assert results[0]["section"] == "Energiewende: History"
    assert results[0]["url"] == "https://en.wikipedia.org/wiki/Energiewende"
    assert set(results[0]) == {"title", "section", "url", "revision_id", "score", "snippet", "truncated"}
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_wikipedia_k_and_errors(box):
    assert len(ok(box, "search_wikipedia", query="capacity megawatts", k=2)["results"]) == 2
    assert "k must be" in refused(box, "search_wikipedia", query="capacity", k=11)
    assert "words" in refused(box, "search_wikipedia", query="what is the")
    assert ok(box, "search_wikipedia", query="zzzqqqxxv")["results"] == []


def test_read_wikipedia(box):
    result = ok(box, "read_wikipedia", title="Energy in Iceland")
    assert result["text"] == synthetic_text("Energy in Iceland")
    assert result["retrieved"] == TODAY and result["start"] == 0
    assert result["total_chars"] == len(result["text"])
    part = ok(box, "read_wikipedia", title="Energy in Iceland", start=5, length=10)
    assert part["text"] == synthetic_text("Energy in Iceland")[5:15]


def test_read_wikipedia_errors(box):
    assert "Capacity factor" in refused(box, "read_wikipedia", title="Capacity Factor")
    assert "start" in refused(box, "read_wikipedia", title="Capacity factor", start=-1)
    assert "length" in refused(box, "read_wikipedia", title="Capacity factor", length=0)
    assert "length" in refused(box, "read_wikipedia", title="Capacity factor", length=8001)


def test_tool_descriptions_name_the_snapshot(wiki):
    search = SearchWikipediaTool(wiki)
    read = ReadWikipediaTool(wiki)
    assert "snapshot" in search.description and TODAY in search.description
    assert "Capacity factor" in read.description


# Registry and offline sources, with and without a snapshot


def _data_dir_with(tmp_path, snapshot_folder=None):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("eia", "arxiv"):
        (data / name).symlink_to(DATA / name, target_is_directory=True)
    if snapshot_folder is not None:
        (data / "wikipedia").symlink_to(snapshot_folder, target_is_directory=True)
    return data


def test_without_snapshot_nothing_changes(tmp_path, energy_tasks):
    data = _data_dir_with(tmp_path)
    assert offline_sources(data) == OFFLINE_SOURCES
    (data / "wikipedia").mkdir()
    assert offline_sources(data) == OFFLINE_SOURCES
    assert offline_sources(DATA) == OFFLINE_SOURCES
    assert sum(runnable_offline(t, offline_sources(data)) for t in energy_tasks) == 28


def test_with_snapshot_all_32_tasks_run_offline(tmp_path, energy_tasks, full_snapshot):
    data = _data_dir_with(tmp_path, full_snapshot)
    assert offline_sources(data) == OFFLINE_SOURCES + ("wikipedia",)
    db = tmp_path / "energy.sqlite"
    build_database(DATA / "energy" / "owid_energy.csv", db)
    registry = offline_registry(data, db)
    assert {"search_wikipedia", "read_wikipedia"} <= set(registry.names())
    for task in energy_tasks:
        assert runnable_offline(task, offline_sources(data)), task.id
        assert registry.unknown_tools(task) == (), task.id


def test_broken_snapshot_is_an_error_not_a_silent_skip(tmp_path, full_snapshot):
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "Capacity_factor.json").write_bytes((full_snapshot / "Capacity_factor.json").read_bytes())
    data = _data_dir_with(tmp_path, folder)
    with pytest.raises(SnapshotError):
        offline_sources(data)
    with pytest.raises(SnapshotError):
        offline_registry(data, tmp_path / "unused.sqlite")


def test_runnable_offline_default_is_unchanged(energy_tasks):
    task = next(t for t in energy_tasks if "source:wikipedia" in t.tags)
    assert not runnable_offline(task)
    assert runnable_offline(task, OFFLINE_SOURCES + ("wikipedia",))
    assert not runnable_offline(dataclasses.replace(task, tags=("source:satellite",)), OFFLINE_SOURCES + ("wikipedia",))


# Command line


def test_main_writes_the_snapshot(tmp_path, capsys):
    out = tmp_path / "w"
    code = main(["--out", str(out)], fetch=StubWiki(SNAPSHOT_TITLES), today=TODAY)
    assert code == 0
    printed = capsys.readouterr().out
    assert "7 pages" in printed and str(out) in printed
    assert set(load_wikipedia(out).pages) == {t for ts in SNAPSHOT_TITLES.values() for t in ts}


def test_main_reports_an_error_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "w"
    code = main(["--out", str(out)], fetch=StubWiki(SNAPSHOT_TITLES, missing={"Capacity factor"}), today=TODAY)
    assert code == 1
    assert "Capacity factor" in capsys.readouterr().err
    assert not out.exists()


def test_main_default_out_is_data_wikipedia(tmp_path):
    code = main([], root=tmp_path, fetch=StubWiki(SNAPSHOT_TITLES), today=TODAY)
    assert code == 0
    assert (tmp_path / "data" / "wikipedia" / SUMS_FILE).is_file()
