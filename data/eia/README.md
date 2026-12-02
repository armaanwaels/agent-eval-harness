# EIA text snapshots

Two unchanged copies from
[armaanwaels/multi-agent-research-orchestrator](https://github.com/armaanwaels/multi-agent-research-orchestrator)
at commit `fdb7aeb737dd4f2755e6163f50142f5ec0e8e7fb`. Each copy was compared byte for byte
with `git show fdb7aeb:<path>` on Dec 2, 2026.

| Here | There | What | Pinned sha256 |
|---|---|---|---|
| `docs/*.md` (30 files) | `data/docs/*.md` | U.S. EIA "Energy Explained" pages as markdown | `docs/SHA256SUMS` lists each file; the list itself has sha256 `1e0c4fba5e89d4732f98ab774e3824d1209f8484739a93747f9e465a337d3164` |
| `web_fixture.jsonl` (40 lines) | `data/web_fixture.jsonl` | U.S. EIA "Today in Energy" articles, the offline stand-in for web search | `9acef83fbe7057b62fb2e52a7e860593c31929f428d55f4b3f8303bb1ceb2f42` |

`.gitattributes` marks these files `-text` so git keeps the bytes, and the hashes, the same on
every checkout. To check the pages by hand:

```
cd data/eia/docs && sha256sum -c SHA256SUMS
```

## Where they come from

The orchestrator's `scripts/fetch_sources.py` downloaded each page from
`https://www.eia.gov/energyexplained/...` and the articles from
`https://www.eia.gov/todayinenergy/...`. Each page keeps its source URL on its third line. Each
article keeps its URL and publication date. The script does not record the download date, so it
is not known exactly. The newest article is dated September 18, 2026.

## Licence

The EIA "Copyrights and Reuse" page (https://www.eia.gov/about/copyrights_reuse.php) says, read
on Dec 2, 2026:

> U.S. government publications are in the public domain and are not subject to copyright
> protection. However, if you use or reproduce any of our information products, you should use
> an acknowledgment, which includes the publication date, such as: "Source: U.S. Energy
> Information Administration (Oct 2008)."

Acknowledgment: Source: U.S. Energy Information Administration, "Energy Explained" pages and
"Today in Energy" articles, dates as given in each file. Some pages credit a photo or a figure to
another party (for example a line "Source: NASA"). Only the text was copied, but such credits
are kept as they appear.

## How it is used

`agent_eval_harness.corpora` loads both files, checks the hashes and the shape of every record,
and refuses anything that differs. `agent_eval_harness.fixture_tools` builds `search_docs`,
`read_doc`, `search_web` and `read_article` on them with plain keyword search, so a search gives
the same results on every run.

Do not edit these files. A newer snapshot means new files with new hashes and a new task file
version, because the reference answers quote these texts.
