"""World files of real records for `gen.real`, from the raw data.

    python -m memshift.gen.real_build enron  RAW.tar.gz OUT_DIR   (CMU release of 2015-05-07)
    python -m memshift.gen.real_build fetch  RAW_DIR    owner/name ...   (needs the `gh` CLI)
    python -m memshift.gen.real_build github RAW_DIR    OUT_DIR

`enron` and `github` write `<dataset>_<index>.json` and `<dataset>_selection.json`. The rules below
read dates, volumes and gold only, never a model.

Enron. A mailbox is one directory of the release. Copies of a message in several folders count once
(same date, sender, subject and body). The owner's addresses are the senders of the messages in the
folders whose name contains "sent"; a message from one of them is `sent`, any other `received`. A
person's name is the most frequent X-From name of the address over the whole mailbox (an identity
label: it carries no value). Times are the header's local clock.
The fork is the week whose lowest weekly number of received messages, from eight weeks before to
eight weeks after, is highest; the world starts 26 weeks before the fork. Mailboxes are ranked by
that lowest weekly number, and those with no sent message in the world or more than MAX_RECORDS
messages are left out.

GitHub. A world is one public repository; the fork is FORK, the world starts 26 weeks before it and
holds every issue opened from then on. The revisions of an issue replay its label, assignment,
title, close and reopen events. The body is the current one (its edits carry no history).
Repositories with fewer than MIN_ISSUES or more than MAX_ISSUES issues in the world are left out.

Definitions and point items. A definition stays in a world if, under both versions, its gold is
non-empty at three or more of the five times (the fork and 1, 2, 4 and 8 weeks later), has at most
MAX_SET members at each, and is not the same at all five. Point items are the N_POINTS most frequent
senders (or labels) of the eight weeks before the fork.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path
from typing import Any

from memshift.gen.model import fmt_ts, parse_ts
from memshift.gen.real import REAL_DEFS, evaluate, make_world
from memshift.gen.state import SourceLog

N_WORLDS = 14
N_POINTS = 6
MAX_SET = 25
MAX_RECORDS = 8000
BODY_CAP = 4000  # characters
BEFORE, AFTER = timedelta(weeks=26), timedelta(weeks=8)
CHECKS = tuple(timedelta(weeks=k) for k in (0, 1, 2, 4, 8))
FORK = datetime(2026, 9, 28)
MIN_ISSUES, MAX_ISSUES = 200, 800
_PREFIX_RE = re.compile(r"^\s*((re|fw|fwd)\s*(\[\d+\])?\s*:\s*)+", re.I)
Row = dict[str, Any]


def thread_of(subject: str) -> str:
    return re.sub(r"\s+", " ", _PREFIX_RE.sub("", subject)).strip().lower()


def clean_name(raw: str, addr: str) -> str:
    """An X-From value as a plain full name; the address when it holds none."""
    name = re.sub(r"\s+", " ", re.sub(r"<.*|\s*@.*|/.*", "", raw.replace('"', ""))).strip(" '")
    if m := re.fullmatch(r"([^,]+), *([^,]+)", name):
        name = f"{m.group(2)} {m.group(1)}"
    name = name.replace(",", " ").strip()
    return name if re.search(r"[A-Za-z]{2}", name) else addr


def read_mailboxes(raw: Path) -> dict[str, list[Row]]:
    parser = BytesParser(policy=policy.compat32)
    boxes: dict[str, list[Row]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    with tarfile.open(raw, "r|gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) < 4:
                continue
            f = tar.extractfile(m)
            assert f is not None
            msg = parser.parsebytes(f.read())
            try:
                ts = parsedate_to_datetime(str(msg["Date"])).replace(tzinfo=None)
            except (TypeError, ValueError):
                continue
            addr = str(msg["From"] or "").strip().lower()
            if not 1999 <= ts.year <= 2002 or "@" not in addr:
                continue
            payload = msg.get_payload(decode=True)
            body = payload.decode("utf-8", "replace") if isinstance(payload, bytes) else ""
            subject = re.sub(r"\s+", " ", str(msg["Subject"] or "")).strip()
            digest = hashlib.sha256(f"{ts}|{addr}|{subject}|{body}".encode()).hexdigest()
            box, folder = parts[1], parts[2].lower()
            sent = "sent" in folder
            if digest in seen[box] and not sent:
                continue
            to = [a.lower() for _, a in getaddresses([str(msg["To"] or "")]) if "@" in a]
            row = {
                "id": digest[:12],
                "ts": ts,
                "addr": addr,
                "xfrom": str(msg["X-From"] or ""),
                "to": list(dict.fromkeys(to)),
                "subject": subject,
                "body": body.strip()[:BODY_CAP],
                "sent_folder": sent,
            }
            seen[box].add(digest)
            boxes[box].append(row)
    return boxes


def mailbox(rows: list[Row]) -> tuple[list[Row], int, datetime] | None:
    """The deduplicated messages with their direction, the lowest weekly volume and the fork."""
    senders = Counter(r["addr"] for r in rows if r["sent_folder"])
    total = sum(senders.values())
    own = {a for a, n in senders.items() if n >= 0.05 * total}
    if not own:
        return None
    msgs = sorted({r["id"]: r for r in rows}.values(), key=lambda r: (r["ts"], r["id"]))
    origin = datetime(1999, 1, 4)  # a Monday
    weekly = Counter((r["ts"] - origin).days // 7 for r in msgs if r["addr"] not in own)
    best = max(range(26, 200), key=lambda w: (min(weekly[x] for x in range(w - 8, w + 8)), -w))
    low = min(weekly[x] for x in range(best - 8, best + 8))
    fork = origin + timedelta(weeks=best)
    names: dict[str, Counter[str]] = defaultdict(Counter)
    for r in msgs:
        names[r["addr"]][clean_name(r["xfrom"], r["addr"])] += 1
    for r in msgs:
        r["direction"] = "sent" if r["addr"] in own else "received"
        r["name"] = min(names[r["addr"]].items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return [r for r in msgs if fork - BEFORE <= r["ts"] <= fork + AFTER], low, fork


def finish(dataset: str, name: str, fork: datetime, events: list[Any], points: list[str]) -> Row:
    """A world file with the definitions that pass the gold rule, and why others did not."""
    source = "mail" if dataset == "enron" else "issues"
    data: Row = {
        "dataset": dataset,
        "index": 0,
        "name": name,
        "start": fmt_ts(fork - BEFORE),
        "fork": fmt_ts(fork),
        "end": fmt_ts(fork + AFTER),
        "events": events,
        "points": points,
        "definitions": [k for k, d in REAL_DEFS.items() if d.source == source],
    }
    log = SourceLog(make_world(data).events)
    times = [fork + d for d in CHECKS]
    sizes: Row = {}
    for k in list(data["definitions"]):
        ok = True
        for v in ("v1", "v2"):
            golds = [evaluate(k, log.snapshot(t), t, v)[0] for t in times]
            n = [len(g) for g in golds]
            sizes[f"{k} {v}"] = n
            ok &= sum(x > 0 for x in n) >= 3 and max(n) <= MAX_SET
            ok &= any(g != golds[0] for g in golds)
        if not ok:
            data["definitions"].remove(k)
    data["gold_sizes"] = sizes
    return data


def enron(raw: Path) -> tuple[list[Row], list[Row]]:
    ranked = []
    for box, rows in read_mailboxes(raw).items():
        got = mailbox(rows)
        if got is None:
            continue
        msgs, low, fork = got
        n_sent = sum(r["direction"] == "sent" for r in msgs)
        ranked.append((low, box, msgs, fork, n_sent))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    worlds: list[Row] = []
    table: list[Row] = []
    for low, box, msgs, fork, n_sent in ranked:
        keep = n_sent > 0 and len(msgs) <= MAX_RECORDS and len(worlds) < N_WORLDS
        table.append(
            {"mailbox": box, "low_week": low, "n": len(msgs), "sent": n_sent, "kept": keep}
        )
        if not keep:
            continue
        events = [
            [
                fmt_ts(r["ts"]),
                f"mail:{r['id']}",
                1,
                {
                    "direction": r["direction"],
                    "from_name": r["name"],
                    "from_addr": r["addr"],
                    "to": r["to"],
                    "subject": r["subject"],
                    "thread": thread_of(r["subject"]),
                    "body": r["body"],
                    "sent": r["ts"].strftime("%Y-%m-%d %H:%M"),
                    "cluster": f"thread:{thread_of(r['subject']) or r['id']}",
                },
            ]
            for r in msgs
        ]
        recent = Counter(
            r["name"]
            for r in msgs
            if r["direction"] == "received" and fork - timedelta(weeks=8) <= r["ts"] < fork
        )
        worlds.append(finish("enron", box, fork, events, top(recent)))
    return worlds, table


def top(counts: Counter[str]) -> list[str]:
    return [n for n, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:N_POINTS]]


def issue_events(issue: Row, start: datetime, end: datetime) -> list[Any]:
    """One event per state of the issue: as opened, then after each change."""

    def when(s: str) -> datetime:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")

    def login(x: Row | None) -> str:
        return str((x or {}).get("login") or "ghost")

    created = when(issue["createdAt"])
    if not start <= created <= end:
        return []
    changes = issue["timelineItems"]["nodes"]
    renames = [c for c in changes if c["__typename"] == "RenamedTitleEvent"]
    state: Row = {
        "number": issue["number"],
        "title": renames[0]["previousTitle"] if renames else issue["title"],
        "author": login(issue["author"]),
        "state": "open",
        "created": created.strftime("%Y-%m-%d %H:%M"),
        "closed": None,
        "labels": [],
        "assignees": [],
        "body": (issue["body"] or "")[:BODY_CAP],
        "cluster": f"issue:{issue['number']}",
    }
    out = [[fmt_ts(created), f"issue:{issue['number']}", 1, dict(state)]]
    for c in changes:
        ts, kind = when(c["createdAt"]), c["__typename"]
        if kind in ("LabeledEvent", "UnlabeledEvent"):
            labels = set(state["labels"]) - {c["label"]["name"]}
            state["labels"] = sorted(labels | ({c["label"]["name"]} if kind[0] == "L" else set()))
        elif kind in ("AssignedEvent", "UnassignedEvent"):
            who = login(c["assignee"])
            people = set(state["assignees"]) - {who}
            state["assignees"] = sorted(people | ({who} if kind[0] == "A" else set()))
        elif kind == "RenamedTitleEvent":
            state["title"] = c["currentTitle"]
        elif kind == "ClosedEvent":
            state.update(state="closed", closed=ts.strftime("%Y-%m-%d %H:%M"))
        elif kind == "ReopenedEvent":
            state.update(state="open", closed=None)
        else:
            continue
        if ts > end:
            break
        if fmt_ts(ts) == out[-1][0]:  # changes of one minute are one revision
            out[-1][3] = dict(state)
        else:
            out.append([fmt_ts(ts), out[0][1], len(out) + 1, dict(state)])
    return out


def github(raw: Path) -> tuple[list[Row], list[Row]]:
    worlds: list[Row] = []
    table: list[Row] = []
    for path in sorted(raw.glob("*.json")):
        repo = json.loads(path.read_text())
        events = [e for i in repo["issues"] for e in issue_events(i, FORK - BEFORE, FORK + AFTER)]
        events.sort(key=lambda e: (e[0], e[1], e[2]))
        n = sum(e[2] == 1 for e in events)
        recent = Counter(
            name
            for e in {e[1]: e for e in events if parse_ts(e[0]) < FORK}.values()
            if parse_ts(e[3]["created"].replace(" ", "T")) >= FORK - timedelta(weeks=8)
            for name in e[3]["labels"]
        )
        cut = sum(i["timelineItems"]["totalCount"] > 100 for i in repo["issues"])
        keep = MIN_ISSUES <= n <= MAX_ISSUES and len(worlds) < N_WORLDS
        table.append(
            {"repository": repo["name"], "issues": n, "n": len(events), "cut": cut, "kept": keep}
        )
        if keep:
            worlds.append(finish("github", repo["name"], FORK, events, top(recent)))
    return worlds, table


QUERY = """
query($o:String!,$r:String!,$c:String){repository(owner:$o,name:$r){issues(first:40,after:$c,
orderBy:{field:CREATED_AT,direction:DESC}){pageInfo{endCursor hasNextPage}
nodes{number title createdAt author{login} body
timelineItems(first:100,itemTypes:[LABELED_EVENT,UNLABELED_EVENT,ASSIGNED_EVENT,UNASSIGNED_EVENT,
CLOSED_EVENT,REOPENED_EVENT,RENAMED_TITLE_EVENT]){totalCount nodes{__typename
... on LabeledEvent{createdAt label{name}} ... on UnlabeledEvent{createdAt label{name}}
... on AssignedEvent{createdAt assignee{... on User{login} ... on Bot{login}}}
... on UnassignedEvent{createdAt assignee{... on User{login} ... on Bot{login}}}
... on ClosedEvent{createdAt} ... on ReopenedEvent{createdAt}
... on RenamedTitleEvent{createdAt previousTitle currentTitle}}}}}}}"""


def fetch(raw: Path, repos: list[str]) -> None:
    """The issues opened since the start of the GitHub worlds, with their histories."""
    raw.mkdir(parents=True, exist_ok=True)
    start = (FORK - BEFORE).strftime("%Y-%m-%dT%H:%M:%SZ")
    for full in repos:
        owner, name = full.split("/")
        issues: list[Row] = []
        cursor: list[str] = []
        while True:
            args = ["-f", f"query={QUERY}", "-f", f"o={owner}", "-f", f"r={name}", *cursor]
            out = subprocess.run(["gh", "api", "graphql", *args], capture_output=True, check=True)
            page = json.loads(out.stdout)["data"]["repository"]["issues"]
            issues += page["nodes"]
            cursor = ["-f", f"c={page['pageInfo']['endCursor']}"]
            if not page["pageInfo"]["hasNextPage"] or page["nodes"][-1]["createdAt"] < start:
                break
        issues = [i for i in issues if i["createdAt"] >= start]
        path = raw / f"{full.replace('/', '__')}.json"
        path.write_text(json.dumps({"name": full, "issues": issues}))
        print(full, len(issues))


def main() -> None:
    if sys.argv[1] == "fetch":
        fetch(Path(sys.argv[2]), sys.argv[3:])
        return
    dataset, raw, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    worlds, table = (enron if dataset == "enron" else github)(raw)
    out.mkdir(parents=True, exist_ok=True)
    for i, w in enumerate(worlds):
        w["index"] = i
        (out / f"{dataset}_{i:02d}.json").write_text(json.dumps(w))
        n = [len(w["events"]), len(w["points"]), len(w["definitions"])]
        print(i, w["name"], w["fork"], "events/points/definitions", *n)
    (out / f"{dataset}_selection.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
