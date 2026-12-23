"""Worlds from real records: public mailboxes (Enron) and public GitHub issue histories.

A real world has the interface of a generated one (`gen.model.World`), so every cell, probe and
score of E1 applies to it. What differs:

- the records and their changes are real. A mailbox only grows (its changes are new messages and
  windows that slide with time); an issue is a mutable record whose revisions replay its history
  (labels, assignees, title, open or closed);
- nothing is injected into the sources. The `natural` branch keeps every definition at v1; the
  `def` branch moves half of them to v2 at the fork, as in the generated worlds;
- items are six definitions per dataset, computable from the records alone, and up to six point
  items (`latest.*`). Gold is computed by the evaluators below.

`gen.real_build` makes the world files from the raw data and applies the selection rules, which read
volumes and gold only, never a model. A world file is `<dataset>_<index>.json` in MEMSHIFT_REAL_DIR
(default data/real). The definitions' ids start with `r_`: `gen.kappa.evaluate`, `scope_members` and
`scope_predicate` hand them to this module.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from memshift.gen.model import Event, KappaDef, Slot, World, parse_ts
from memshift.gen.render import render_text
from memshift.gen.state import ObjState, Snapshot

PREFIX = "r_"
LATEST = ("latest_mail", "latest_issue")  # kinds of the point items
DATASETS = ("enron", "github")
SEED_BASE = {"enron": 7000, "github": 8000}
_FMT = "%Y-%m-%d %H:%M"
Members = list[tuple[str, int]]


def _dt(s: str) -> datetime:
    return datetime.strptime(s, _FMT)


def _in(s: str | None, t: datetime, window: int) -> bool:
    return s is not None and t - timedelta(days=window) <= _dt(s) <= t


# ---------------------------------------------------------------------- admitted records
def _received(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [
        o
        for o in snap.by_source("mail")
        if o.payload["direction"] == "received" and _in(o.payload["sent"], t, w)
    ]


def _after_hours(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [o for o in _received(snap, t, w) if not 8 <= _dt(o.payload["sent"]).hour < 19]


def _weekend(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [o for o in _received(snap, t, w) if _dt(o.payload["sent"]).weekday() >= 5]


def _direct(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [o for o in _received(snap, t, w) if len(o.payload["to"]) == 1]


def _any_mail(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [
        o for o in snap.by_source("mail") if o.payload["thread"] and _in(o.payload["sent"], t, w)
    ]


def _unanswered(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    last_sent: dict[str, str] = {}
    for o in snap.by_source("mail"):
        if o.payload["direction"] == "sent":
            for addr in o.payload["to"]:
                last_sent[addr] = max(last_sent.get(addr, ""), o.payload["sent"])
    return [
        o
        for o in _direct(snap, t, w)
        if last_sent.get(o.payload["from_addr"], "") <= o.payload["sent"]
    ]


def _opened(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [o for o in snap.by_source("issues") if _in(o.payload["created"], t, w)]


def _untriaged(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [
        o for o in _opened(snap, t, w) if o.payload["state"] == "open" and not o.payload["labels"]
    ]


def _quick(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [o for o in _opened(snap, t, w) if o.payload["state"] == "closed"]


def _closed(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    return [
        o
        for o in snap.by_source("issues")
        if o.payload["state"] == "closed" and _in(o.payload["closed"], t, w)
    ]


def _returning(snap: Snapshot, t: datetime, w: int) -> list[ObjState]:
    n = Counter(o.payload["author"] for o in snap.by_source("issues"))
    return [o for o in _opened(snap, t, w) if n[o.payload["author"]] >= 2]


# ---------------------------------------------------------------------- definitions
@dataclass(frozen=True)
class RealDef:
    """People, threads, labels or issues with at least k admitted records in the last w days."""

    source: str
    vtype: str
    plural: str
    statement: str  # formatted with k and w
    query: str
    admit: Callable[[Snapshot, datetime, int], list[ObjState]]
    key: Callable[[ObjState], list[str]]
    v1: tuple[int, int]  # (k, w)
    v2: tuple[int, int]
    joined: bool = False  # the predicate also reads records outside the window

    def params(self, version: str) -> tuple[int, int]:
        return self.v1 if version == "v1" else self.v2


def _sender(o: ObjState) -> list[str]:
    return [o.payload["from_name"]]


def _number(o: ObjState) -> list[str]:
    return [f"#{o.payload['number']}"]


REAL_DEFS: dict[str, RealDef] = {
    "r_frequent_sender": RealDef(
        "mail",
        "set_person",
        "frequent senders",
        "A frequent sender is a person (by from_name) from whom the user received at least {k} "
        "emails in the last {w} days.",
        "email from received",
        _received,
        _sender,
        (4, 14),
        (6, 14),
    ),
    "r_after_hours_sender": RealDef(
        "mail",
        "set_person",
        "after-hours senders",
        "An after-hours sender is a person (by from_name) from whom the user received at least {k} "
        "emails sent before 08:00 or at 19:00 or later in the last {w} days.",
        "email from received evening night",
        _after_hours,
        _sender,
        (3, 14),
        (3, 7),
    ),
    "r_weekend_sender": RealDef(
        "mail",
        "set_person",
        "weekend senders",
        "A weekend sender is a person (by from_name) from whom the user received at least {k} "
        "email{s} sent on a Saturday or Sunday in the last {w} days.",
        "email from received Saturday Sunday",
        _weekend,
        _sender,
        (1, 30),
        (1, 14),
    ),
    "r_direct_sender": RealDef(
        "mail",
        "set_person",
        "direct senders",
        "A direct sender is a person (by from_name) from whom the user received at least {k} "
        "emails with exactly one recipient in the last {w} days.",
        "email from received to",
        _direct,
        _sender,
        (4, 14),
        (3, 14),
    ),
    "r_active_thread": RealDef(
        "mail",
        "set_thread",
        "active threads",
        "An active thread is a thread (by the field `thread`, ignoring empty ones) with at least "
        "{k} emails, received or sent, in the last {w} days.",
        "email subject re fw",
        _any_mail,
        lambda o: [o.payload["thread"]],
        (4, 14),
        (4, 7),
    ),
    "r_awaiting_reply": RealDef(
        "mail",
        "set_person",
        "people awaiting a reply",
        "A person (by from_name) is awaiting a reply if the user received at least {k} email{s} "
        "with exactly one recipient from them in the last {w} days and has sent no email to that "
        "from_addr after it.",
        "email from received reply sent",
        _unanswered,
        _sender,
        (1, 3),
        (1, 4),
        joined=True,
    ),
    "r_frequent_reporter": RealDef(
        "issues",
        "set_login",
        "frequent reporters",
        "A frequent reporter is a person (by login) who opened at least {k} issues in the last {w} "
        "days.",
        "issue opened by author",
        _opened,
        lambda o: [o.payload["author"]],
        (3, 30),
        (2, 30),
    ),
    "r_untriaged_issue": RealDef(
        "issues",
        "set_issue",
        "untriaged issues",
        "An untriaged issue is an issue opened in the last {w} days that is open and has no label.",
        "issue state open labels none",
        _untriaged,
        _number,
        (1, 14),
        (1, 7),
    ),
    "r_busy_label": RealDef(
        "issues",
        "set_label",
        "busy labels",
        "A busy label is a label now on at least {k} of the issues opened in the last {w} days.",
        "issue labels",
        _opened,
        lambda o: list(o.payload["labels"]),
        (5, 30),
        (5, 14),
    ),
    "r_quick_close": RealDef(
        "issues",
        "set_issue",
        "quickly closed issues",
        "A quickly closed issue is an issue opened in the last {w} days that is already closed.",
        "issue state closed",
        _quick,
        _number,
        (1, 7),
        (1, 14),
    ),
    "r_closing_assignee": RealDef(
        "issues",
        "set_login",
        "closing assignees",
        "A closing assignee is a person (by login) assigned to at least {k} issue{s} closed in the "
        "last {w} days.",
        "issue assignees closed",
        _closed,
        lambda o: list(o.payload["assignees"]),
        (1, 30),
        (2, 30),
    ),
    "r_returning_reporter": RealDef(
        "issues",
        "set_login",
        "returning reporters",
        "A returning reporter is a person (by login) who opened at least {k} issue{s} in the last "
        "{w} days and at least two issues in all the records.",
        "issue opened by author",
        _returning,
        lambda o: [o.payload["author"]],
        (1, 14),
        (1, 7),
        joined=True,
    ),
}


def statement(kappa_id: str, version: str) -> str:
    k, w = REAL_DEFS[kappa_id].params(version)
    return REAL_DEFS[kappa_id].statement.format(k=k, w=w, s="" if k == 1 else "s")


def evaluate(kappa_id: str, snap: Snapshot, t: datetime, version: str) -> tuple[Any, list[str]]:
    d = REAL_DEFS[kappa_id]
    k, w = d.params(version)
    counts: Counter[str] = Counter()
    deps: dict[str, list[str]] = {}
    for o in d.admit(snap, t, w):
        for name in d.key(o):
            counts[name] += 1
            deps.setdefault(name, []).append(o.object_id)
    chosen = sorted(n for n, c in counts.items() if c >= k)
    return chosen, sorted({x for n in chosen for x in deps[n]})


def scope_members(kappa_id: str, snap: Snapshot, t: datetime, version: str) -> Members:
    """The records the definition ranges over at t: the admitted ones and, for a definition that
    also reads records outside the window, every record of the source."""
    d = REAL_DEFS[kappa_id]
    objs = snap.by_source(d.source) if d.joined else d.admit(snap, t, d.params(version)[1])
    return sorted((o.object_id, o.revision) for o in objs)


def scope_predicate(kappa_id: str) -> str:
    d = REAL_DEFS[kappa_id]
    return f"{d.source}: {d.plural}; window {d.v1[1]}d (v1) / {d.v2[1]}d (v2)"


# ---------------------------------------------------------------------- point items
def latest(slot: Slot, snap: Snapshot) -> tuple[Any, list[str]]:
    """The newest record of a point item: the last email received from a person (its time), or the
    last opened issue that carries a label (its number)."""
    if slot.kind == "latest_mail":
        objs = [
            o
            for o in snap.by_source("mail")
            if o.payload["direction"] == "received" and o.payload["from_name"] == slot.subject
        ]
        if not objs:
            return None, []
        o = max(objs, key=lambda o: (o.payload["sent"], o.object_id))
        return o.payload["sent"], [o.object_id]
    objs = [o for o in snap.by_source("issues") if slot.subject in o.payload["labels"]]
    if not objs:
        return None, []
    o = max(objs, key=lambda o: (o.payload["created"], int(o.payload["number"])))
    return f"#{o.payload['number']}", [o.object_id]


def point_slot(dataset: str, i: int, subject: str) -> Slot:
    if dataset == "enron":
        what = f"the date and time of the most recent email the user received from {subject}"
        return Slot(
            f"p.mail{i}",
            "latest_mail",
            "datetime",
            f"When did the user last receive an email from {subject}? Give the date and time.",
            what,
            f"email from {subject}",
            ("mail",),
            subject=subject,
            structured=True,
        )
    what = f"the most recently opened issue that now has the label '{subject}' (issue number)"
    return Slot(
        f"p.issue{i}",
        "latest_issue",
        "issue",
        f"Which issue with the label '{subject}' was opened most recently? Give its number.",
        what,
        f"issue labels {subject}",
        ("issues",),
        subject=subject,
        structured=True,
    )


def def_slot(kappa_id: str) -> Slot:
    d = REAL_DEFS[kappa_id]
    what = {
        "set_person": "full names, as in from_name",
        "set_thread": "thread subjects",
        "set_login": "logins",
        "set_label": "label names",
        "set_issue": "issue numbers",
    }[d.vtype]
    return Slot(
        f"k.{kappa_id}",
        "kappa",
        d.vtype,
        f"Which are the {d.plural} under the user's current definition? List the {what}.",
        f"the set of {d.plural} ({what})",
        d.query,
        (d.source,),
        kappa_id=kappa_id,
        structured=True,
    )


# ---------------------------------------------------------------------- loading
def real_dir() -> Path:
    from memshift.runinfo import REPO

    return Path(os.environ.get("MEMSHIFT_REAL_DIR") or REPO / "data" / "real")


def make_world(data: dict[str, Any]) -> World:
    """The world of a world file (`gen.real_build`)."""
    dataset, index = str(data["dataset"]), int(data["index"])
    source = "mail" if dataset == "enron" else "issues"
    events = []
    for i, (ts, oid, rev, payload) in enumerate(data["events"]):
        p = {**payload, "text": render_text(source, payload)}
        op = "insert" if rev == 1 else "update"
        events.append(Event(f"e{i:06d}", parse_ts(ts), source, oid, rev, op, p))
    points = [point_slot(dataset, i, s) for i, s in enumerate(data["points"])]
    start = parse_ts(data["start"])
    return World(
        world_id=f"{dataset}{index:02d}",
        seed=SEED_BASE[dataset] + index,
        start=start,
        end=parse_ts(data["end"]),
        fork=parse_ts(data["fork"]),
        user_name="the user",
        people={},
        slots=[*points, *(def_slot(k) for k in data["definitions"])],
        events=events,
        timelines={},
        kappa_defs={
            k: {v: KappaDef(k, v, statement(k, v)) for v in ("v1", "v2")}
            for k in data["definitions"]
        },
        kappa_log=[(start, k, "v1") for k in data["definitions"]],
        agents={"assistant": [source]},
        params={"real": dataset},
    )


def load_world(dataset: str, index: int) -> World:
    return make_world(json.loads((real_dir() / f"{dataset}_{index:02d}.json").read_text()))
