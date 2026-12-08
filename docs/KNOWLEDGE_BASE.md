# Fork knowledge base

A small, read-only tool that collects the public commit metadata of every direct fork of
[Niko1221/Strata](https://github.com/Niko1221/Strata) into one SQLite file, so an engine developer can ask "who else
changed the HIP prefill path, and when" without opening thousands of repositories. It lives in `tools/kb/`.

It records **claims**, not measurements. A commit message that says "+30 % decode" is a CLAIMED number until someone
reproduces it on their own hardware (see [Claimed versus measured](#claimed-versus-measured)).

## What it collects

For each direct fork it records the commits that are ahead of the upstream default branch (sha, date, author, message,
URL) and the fork's README, once per distinct content. It never clones a repository and never downloads source files.

Example numbers from our last run (label: EXAMPLE from one run, they change every day): 6,447 forks were listed; run 13
rescanned 283 of them (only forks whose `pushed_at` changed since the previous run are rescanned) and found 414 commits
that were new to the knowledge base.

## What it needs

- Python 3 and the `requests` package (`python3 -m pip install requests`).
- Either the GitHub CLI logged in (`gh auth login`), or a token in the `GITHUB_TOKEN` environment variable. The script uses
  the token only to call the public, read-only REST API (list forks, compare commits, read a README). A token with no
  scopes at all is enough for public data. The token is never written to disk or to the log.
- Rate limits: an authenticated client gets 5,000 requests per hour. A first run over thousands of forks needs a few
  thousand requests and the script sleeps and retries by itself when GitHub asks it to wait; a later run only rescans
  forks that changed, so it is much shorter. Never paste a token into an issue, a log or a commit.

## Folder layout of one knowledge base

```
fork-kb/
  forks.sqlite                  tables runs, forks, commits, readmes
  forks.sqlite.gz               snapshot rewritten at the end of every run; restored when forks.sqlite is missing
  readmes/<blob_sha>.md         README contents, stored once per distinct content
  runs/<run>-new-commits.csv    only the commits first seen in that run
  runs/<run>-errors.csv         forks that could not be scanned, with the reason
```

## First run and later runs

```sh
python3 tools/kb/fork_kb.py --help                 # usage; no network, no writes
python3 tools/kb/fork_kb.py --dry-run --kb-dir fork-kb   # shows the settings; no network, writes nothing
python3 tools/kb/fork_kb.py --kb-dir fork-kb       # first run (a real run; use LIMIT=20 for a small trial first)
```

To continue later, copy the previous knowledge base folder to a new one and point the script at it
(`--kb-dir fork-kb-next`, or `KB_DIR=fork-kb-next`): the old run stays untouched and the new run only rescans forks
that changed. `FULL=1` rescans every fork; `--out DIR` puts the run CSV files somewhere else. Set `UPSTREAM=owner/repo`
to index the forks of another repository.

## Queries for engine developers

No `sqlite3` program is needed; Python can run them. Replace the pattern in `like` as you wish.

```sh
python3 - <<'EOF'
import sqlite3
db = sqlite3.connect("fork-kb/forks.sqlite")
q = """select repo, substr(date,1,10), substr(replace(message, char(10), ' '), 1, 90) from commits
       where upstream_history = 0 and lower(message) like ? order by date desc limit 25"""
for pat in ("%gfx1100%", "%rdna3%"):
    print("==", pat)
    for r in db.execute(q, (pat,)): print(*r, sep=" | ")
EOF
```

More one-line queries (run each as `db.execute(...)`):

1. Commits mentioning hipBLASLt, WMMA or MTP:
   `select repo, date, message from commits where upstream_history=0 and (lower(message) like '%hipblaslt%' or lower(message) like '%wmma%' or lower(message) like '% mtp%') order by date desc`
2. Prefill or lookup work:
   `select repo, date, message from commits where upstream_history=0 and (lower(message) like '%prefill%' or lower(message) like '%lookup%') order by date desc`
3. The newest commits of each fork (one row per fork):
   `select repo, max(date), count(*) from commits where upstream_history=0 group by repo order by max(date) desc limit 30`
4. Forks that are ahead of upstream, most active first:
   `select repo, ahead_by, behind_by, pushed_at from forks where ahead_by > 0 order by ahead_by desc limit 30`
5. What the last run added:
   `select repo, date, substr(message,1,80) from commits where first_seen_run=(select max(id) from runs) order by date desc`
6. Authors with the most commits that mention a topic:
   `select author_login, count(*) from commits where lower(message) like '%rocm%' group by author_login order by 2 desc limit 15`
7. The same questions on the CSV of one run, in a spreadsheet or with `python3 -m csv`: open `runs/<run>-new-commits.csv`
   and filter the `message` column.
8. Forks whose README changed since the last run:
   `select repo, name, html_url from readmes where updated_run=(select max(id) from runs)`

`upstream_history = 1` marks old upstream commits that a fork with no common ancestor still carries; leave them out
when you look for fork work (the queries above do).

## Claimed versus measured

Treat every number you find this way as CLAIMED. Before it moves into a change, repeat it on your own card with a paired
A/B (forward and reverse order, a repeat of the reference arm as the noise level, fast-regime starts only) and write the
result down as MEASURED with its noise. A claim that only comes from reading code or a message stays UNVERIFIED. The
README of this branch uses these labels for its own numbers.

## Engine commit knowledge base (method only)

The same idea for the wider engine ecosystem (llama.cpp, vLLM, SGLang, ROCm hipBLASLt, ik_llama.cpp, and others) is in
`tools/kb/engine/`: `fetch.py`, `fetch2.py` and `fetch3.py` fetch commits, releases, tags and merged pull requests since a
start date through the GitHub CLI into `raw/` (cached, resumable), and `process.py` classifies each item by keyword
into topics (decode speed, prefill speed, speculative decoding, MoE offload, KV cache, quantisation, AMD ROCm/HIP,
GEMM tuning, kernels, scheduling) and extracts the numbers a title or body claims. The repository list and the search
queries by topic are plain lists at the top of `fetch.py`; edit them for your own question. No collected data is part of
this branch.
