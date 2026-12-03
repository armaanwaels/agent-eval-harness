"""A pinned snapshot of the Wikipedia pages that 4 imported tasks need.

The tasks t13-germany-coal, t14-uk-coal, t25-capacity-factor and t28-iceland
name the source `wikipedia`. The orchestrator called the live Wikipedia API
for them. Here a script fetches the pages once into `data/wikipedia/`, and the
offline tools `search_wikipedia` and `read_wikipedia` read that snapshot.

Making the snapshot (needs the network, so it is a step in `RUN_THESE.md`):

    python scripts/snapshot_wikipedia.py

It asks the MediaWiki API once for the site licence and once per title in
`SNAPSHOT_TITLES`, and writes one JSON file per page plus `SHA256SUMS`. Each
page file holds the title asked for, the title after redirects, the page id,
the revision id and its timestamp, the date it was fetched, the URL, the
licence as the API states it, the task ids that use it, and the plain text.
Nothing is written unless every page was fetched and checked, and the script
never writes into a folder that already has files.

The text comes from the API's plain text extract of the current revision,
fetched in the same request as the revision id. The extract is how the
orchestrator read pages too, but it was cut at 6000 characters there; here the
whole text is kept and `read_wikipedia` pages through it.

`load_wikipedia` checks every hash in `SHA256SUMS`, every record, that every
title in `SNAPSHOT_TITLES` is there and nothing else, and raises
`SnapshotError` on the first problem. Once a snapshot is committed, the next
run pins the hash of its `SHA256SUMS` here, as is done for the other fixtures.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agent_eval_harness.corpora import CorpusError

API_URL = "https://en.wikipedia.org/w/api.php"
PAGE_URL_PREFIX = "https://en.wikipedia.org/wiki/"
USER_AGENT = "agent-eval-harness/0.1 (https://github.com/armaanwaels/agent-eval-harness)"
SUMS_FILE = "SHA256SUMS"

# Which pages each Wikipedia task needs. Four of these titles (the Germany,
# Ratcliffe and two Iceland pages) were seen as en.wikipedia.org article URLs in
# a web search on Dec 3, 2026; the other three were not looked up. The script
# follows redirects, records both the title asked for and the title it landed
# on, and stops with the title's name if a page does not exist.
SNAPSHOT_TITLES = {
    "t13-germany-coal": ("Energiewende", "Nuclear power in Germany"),
    "t14-uk-coal": ("Ratcliffe-on-Soar Power Station", "Energy in the United Kingdom"),
    "t25-capacity-factor": ("Capacity factor",),
    "t28-iceland": ("Energy in Iceland", "Geothermal power in Iceland"),
}

PAGE_KEYS = (
    "title",
    "requested_title",
    "pageid",
    "revision_id",
    "revision_timestamp",
    "retrieved",
    "url",
    "licence",
    "api",
    "tasks",
    "text",
)

RIGHTS_PARAMS = {"action": "query", "meta": "siteinfo", "siprop": "rightsinfo", "format": "json", "formatversion": "2"}

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_SUMS_LINE = re.compile(r"([0-9a-f]{64})  ([A-Za-z0-9_-]+\.json)")
_HEADING = re.compile(r"(={2,})\s*(.+?)\s*\1\s*")


class SnapshotError(CorpusError):
    """The snapshot could not be made, or a committed snapshot is changed or malformed."""


@dataclass(frozen=True)
class WikiPage:
    title: str
    requested_title: str
    url: str
    revision_id: int
    retrieved: str
    text: str


@dataclass(frozen=True)
class WikiPassage:
    """One section of a page: the unit that search_wikipedia ranks."""

    title: str
    section: str
    url: str
    revision_id: int
    text: str


@dataclass(frozen=True)
class WikiSnapshot:
    pages: dict
    passages: tuple
    licence: dict
    retrieved: tuple


def page_file_name(title):
    """The file a page is stored in: runs of other characters become one underscore."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", title).strip("_") + ".json"


def page_params(title):
    return {
        "action": "query",
        "prop": "extracts|revisions|info",
        "explaintext": "1",
        "redirects": "1",
        "rvprop": "ids|timestamp",
        "inprop": "url",
        "titles": title,
        "format": "json",
        "formatversion": "2",
    }


def make_fetcher(opener=urllib.request.urlopen, timeout=30):
    """A function that sends one GET to the API with the given parameters and returns the JSON."""

    def fetch(params):
        url = API_URL + "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with opener(request, timeout=timeout) as response:
            body = response.read()
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise SnapshotError(f"the API answer to {params.get('titles') or params.get('meta')!r} is not JSON") from None

    return fetch


# Record checks, shared by the writer and the loader


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _text_value(value):
    return isinstance(value, str) and bool(value.strip())


def _check_record(where, record):
    if not isinstance(record, dict):
        raise SnapshotError(f"{where}: must be a JSON object")
    unknown = sorted(set(record) - set(PAGE_KEYS))
    missing = [key for key in PAGE_KEYS if key not in record]
    if unknown or missing:
        raise SnapshotError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    for key in ("title", "requested_title", "text"):
        if not _text_value(record[key]):
            raise SnapshotError(f"{where}: {key!r} must be a non-empty string")
    for key in ("pageid", "revision_id"):
        if not _positive_int(record[key]):
            raise SnapshotError(f"{where}: {key!r} must be a positive integer")
    if not isinstance(record["retrieved"], str) or not _DATE.fullmatch(record["retrieved"]):
        raise SnapshotError(f"{where}: 'retrieved' must be a YYYY-MM-DD date")
    if not isinstance(record["revision_timestamp"], str) or not _TIMESTAMP.fullmatch(record["revision_timestamp"]):
        raise SnapshotError(f"{where}: 'revision_timestamp' must look like 2026-01-31T12:00:00Z")
    if not isinstance(record["url"], str) or not record["url"].startswith(PAGE_URL_PREFIX):
        raise SnapshotError(f"{where}: 'url' must start with {PAGE_URL_PREFIX}")
    if record["api"] != API_URL:
        raise SnapshotError(f"{where}: 'api' must be {API_URL}")
    licence = record["licence"]
    if (
        not isinstance(licence, dict)
        or set(licence) != {"name", "url"}
        or not all(_text_value(v) for v in licence.values())
    ):
        raise SnapshotError(f"{where}: 'licence' must have a non-empty name and url")
    tasks = record["tasks"]
    if not isinstance(tasks, list) or not tasks or not all(_text_value(t) for t in tasks):
        raise SnapshotError(f"{where}: 'tasks' must be a non-empty list of task ids")


# Making the snapshot


def _titles_to_tasks(titles):
    wanted = {}
    for task_id, task_titles in titles.items():
        for title in task_titles:
            wanted.setdefault(title, set()).add(task_id)
    return {title: sorted(ids) for title, ids in sorted(wanted.items())}


def _licence(answer):
    rights = answer.get("query", {}).get("rightsinfo") if isinstance(answer, dict) else None
    if not isinstance(rights, dict) or not _text_value(rights.get("text")) or not _text_value(rights.get("url")):
        raise SnapshotError("the API gave no licence name and URL (meta=siteinfo, siprop=rightsinfo)")
    return {"name": rights["text"], "url": rights["url"]}


def _page_record(requested, task_ids, answer, licence, today):
    where = f"API answer for {requested!r}"
    if not isinstance(answer, dict):
        raise SnapshotError(f"{where}: not a JSON object")
    if "error" in answer:
        raise SnapshotError(f"{where}: API error {answer['error']!r}")
    if "continue" in answer:
        raise SnapshotError(f"{where}: the answer is incomplete (it asks to continue)")
    pages = answer.get("query", {}).get("pages")
    if not isinstance(pages, list) or len(pages) != 1 or not isinstance(pages[0], dict):
        raise SnapshotError(f"{where}: expected exactly one page")
    page = pages[0]
    if page.get("missing") or page.get("invalid"):
        raise SnapshotError(f"no Wikipedia page titled {requested!r}")
    if page.get("ns") != 0:
        raise SnapshotError(f"{where}: not an article (namespace {page.get('ns')!r})")
    revisions = page.get("revisions")
    revision = revisions[0] if isinstance(revisions, list) and len(revisions) == 1 else {}
    timestamp = revision.get("timestamp") if isinstance(revision, dict) else None
    if not _positive_int(revision.get("revid")) or not isinstance(timestamp, str) or not _TIMESTAMP.fullmatch(timestamp):
        raise SnapshotError(f"{where}: expected one revision with an id and a timestamp")
    if not _text_value(page.get("extract")):
        raise SnapshotError(f"{where}: the page has no text")
    url = page.get("fullurl")
    if not isinstance(url, str) or not url.startswith(PAGE_URL_PREFIX):
        raise SnapshotError(f"{where}: 'fullurl' must start with {PAGE_URL_PREFIX}")
    record = {
        "title": page.get("title"),
        "requested_title": requested,
        "pageid": page.get("pageid"),
        "revision_id": revision["revid"],
        "revision_timestamp": timestamp,
        "retrieved": today,
        "url": url,
        "licence": dict(licence),
        "api": API_URL,
        "tasks": list(task_ids),
        "text": page["extract"],
    }
    _check_record(where, record)
    return record


def _encode(record):
    return (json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def snapshot(out_dir, fetch, today, titles=SNAPSHOT_TITLES):
    """Fetch every page in `titles` and write the snapshot. Returns the written records."""
    out_dir = Path(out_dir)
    if not isinstance(today, str) or not _DATE.fullmatch(today):
        raise SnapshotError(f"the retrieval date must be YYYY-MM-DD, got {today!r}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SnapshotError(f"{out_dir} is not empty; the snapshot is only written into an empty or new folder")
    licence = _licence(fetch(dict(RIGHTS_PARAMS)))
    files = {}
    records = []
    for requested, task_ids in _titles_to_tasks(titles).items():
        record = _page_record(requested, task_ids, fetch(page_params(requested)), licence, today)
        name = page_file_name(record["title"])
        if name in files:
            other = files[name]["requested_title"]
            raise SnapshotError(
                f"{other!r} and {requested!r} land on the same page or the same file name ({name}); "
                "list only one of them"
            )
        files[name] = record
        records.append(record)
    out_dir.mkdir(parents=True, exist_ok=True)
    sums = []
    for name in sorted(files):
        data = _encode(files[name])
        (out_dir / name).write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    (out_dir / SUMS_FILE).write_bytes(("\n".join(sums) + "\n").encode("utf-8"))
    return records


# Loading the snapshot


def _sections(title, text):
    sections, heading, lines = [], "", []
    for line in text.splitlines():
        match = _HEADING.fullmatch(line.strip())
        if match:
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = match.group(2), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(f"{title}: {h}" if h else title, body) for h, body in sections if body]


def _read_sums(folder):
    path = folder / SUMS_FILE
    if not path.is_file():
        raise SnapshotError(f"{path}: missing")
    listed = {}
    for number, line in enumerate(path.read_bytes().decode("utf-8", "replace").splitlines(), 1):
        match = _SUMS_LINE.fullmatch(line)
        if not match or match.group(2) in listed:
            raise SnapshotError(f"{path}: line {number} is not '<sha256>  <name>.json' or repeats a name")
        listed[match.group(2)] = match.group(1)
    return listed


def load_wikipedia(folder, expected_titles=SNAPSHOT_TITLES):
    """Load and check a snapshot written by `snapshot`."""
    folder = Path(folder)
    listed = _read_sums(folder)
    present = {p.name for p in folder.glob("*.json")}
    for name in sorted(present - set(listed)):
        raise SnapshotError(f"{folder / name}: not listed in {SUMS_FILE}")
    for name in sorted(set(listed) - present):
        raise SnapshotError(f"{folder / name}: listed in {SUMS_FILE} but missing")
    records = []
    for name in sorted(listed):
        path = folder / name
        data = path.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != listed[name]:
            raise SnapshotError(f"{path}: sha256 is {got}, expected {listed[name]}")
        try:
            record = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise SnapshotError(f"{path}: not valid JSON") from None
        _check_record(path, record)
        if page_file_name(record["title"]) != name:
            raise SnapshotError(f"{path}: the file name does not match the title {record['title']!r}")
        records.append(record)

    wanted = _titles_to_tasks(expected_titles)
    have = {r["requested_title"]: r for r in records}
    missing = sorted(set(wanted) - set(have))
    extra = sorted(set(have) - set(wanted))
    if missing or extra or len(have) != len(records):
        raise SnapshotError(f"{folder}: titles missing {missing}, not asked for {extra}, or asked for twice")
    for title, record in have.items():
        if record["tasks"] != wanted[title]:
            raise SnapshotError(f"{folder}: page {title!r} lists tasks {record['tasks']}, expected {wanted[title]}")
    licences = {json.dumps(r["licence"], sort_keys=True) for r in records}
    if len(licences) != 1:
        raise SnapshotError(f"{folder}: the pages do not all state the same licence")

    pages, passages = {}, []
    for record in sorted(records, key=lambda r: r["title"]):
        page = WikiPage(
            title=record["title"],
            requested_title=record["requested_title"],
            url=record["url"],
            revision_id=record["revision_id"],
            retrieved=record["retrieved"],
            text=record["text"],
        )
        pages[page.title] = page
        passages.extend(
            WikiPassage(page.title, section, page.url, page.revision_id, body)
            for section, body in _sections(page.title, page.text)
        )
    return WikiSnapshot(
        pages=pages,
        passages=tuple(passages),
        licence=dict(records[0]["licence"]),
        retrieved=tuple(sorted({r["retrieved"] for r in records})),
    )


def main(argv=None, root=None, fetch=None, today=None):
    parser = argparse.ArgumentParser(description="Fetch the Wikipedia pages the energy tasks need into a snapshot.")
    parser.add_argument("--out", type=Path, help="folder to write (default data/wikipedia)")
    args = parser.parse_args(argv)
    out = args.out or (root and Path(root) / "data" / "wikipedia")
    if not out:
        parser.error("--out is required")
    fetch = fetch or make_fetcher()
    today = today or datetime.now(UTC).date().isoformat()
    try:
        records = snapshot(out, fetch, today)
    except (SnapshotError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for record in records:
        print(f"{record['title']}: revision {record['revision_id']} ({record['revision_timestamp']})")
    print(f"wrote {len(records)} pages and {SUMS_FILE} to {out}, retrieved {today}")
    print(f"licence stated by the API: {records[0]['licence']['name']} ({records[0]['licence']['url']})")
    return 0
