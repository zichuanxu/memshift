"""Worlds of real records (`gen.real`, `gen.real_build`): evaluators, point items, histories."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memshift.gen.gold import gold_at
from memshift.gen.kappa import evaluate, scope_members, scope_predicate
from memshift.gen.model import fmt_ts
from memshift.gen.real import REAL_DEFS, make_world, statement
from memshift.gen.real_build import clean_name, issue_events, mailbox, thread_of
from memshift.gen.shifts import generate_branch
from memshift.gen.state import SourceLog
from memshift.holdmem.checker import check, fallback
from memshift.holdmem.program import program_request
from memshift.holdmem.rule import rule_request, run_rule
from memshift.holdmem.writer import Citation

FORK = datetime(2001, 5, 7)  # a Monday
ME = "me@x.com"


def mail(i: int, ts: datetime, name: str, to: list[str], sent: bool = False, subj: str = "") -> Any:
    addr = ME if sent else f"{name.split()[0].lower()}@x.com"
    payload = {
        "direction": "sent" if sent else "received",
        "from_name": name,
        "from_addr": addr,
        "to": to,
        "subject": subj,
        "thread": thread_of(subj),
        "body": "text",
        "sent": ts.strftime("%Y-%m-%d %H:%M"),
        "cluster": f"thread:{i}",
    }
    return [fmt_ts(ts), f"mail:{i}", 1, payload]


def at(days: float, hour: int = 12) -> datetime:
    return (FORK - timedelta(days=days)).replace(hour=hour)


@pytest.fixture
def data() -> dict[str, Any]:
    events = [
        *(mail(i, at(i + 1), "Ann Lee", [ME], subj="Re: Budget") for i in range(4)),
        mail(10, at(20), "Bob Roy", [ME, "z@x.com"]),
        mail(11, at(2, 21), "Bob Roy", [ME]),
        mail(12, at(2), "Me", ["ann@x.com"], sent=True, subj="FW: budget"),
        mail(13, at(-3), "Bob Roy", [ME]),
    ]
    events.sort(key=lambda e: e[0])
    return {
        "dataset": "enron",
        "index": 3,
        "start": fmt_ts(FORK - timedelta(weeks=26)),
        "fork": fmt_ts(FORK),
        "end": fmt_ts(FORK + timedelta(weeks=8)),
        "events": events,
        "points": ["Bob Roy"],
        "definitions": [k for k, d in REAL_DEFS.items() if d.source == "mail"],
    }


def test_mail_definitions(data: Any) -> None:
    world = make_world(data)
    snap = SourceLog(world.events).snapshot(FORK)

    def value(kid: str, version: str = "v1") -> Any:
        return evaluate(kid, snap, FORK, version)[0]

    assert value("r_frequent_sender") == ["Ann Lee"] and value("r_frequent_sender", "v2") == []
    assert value("r_after_hours_sender") == []  # one evening email, and two are needed
    assert value("r_weekend_sender") == ["Ann Lee", "Bob Roy"]
    assert value("r_direct_sender") == ["Ann Lee"]
    assert value("r_active_thread") == ["budget"]  # four replies and one forward
    # Ann wrote again after the user's email of two days ago; Bob was never answered
    assert value("r_awaiting_reply") == ["Ann Lee", "Bob Roy"]
    assert value("r_awaiting_reply", "v2") == ["Ann Lee", "Bob Roy"]


def test_gold_point_item_and_scope(data: Any) -> None:
    world = make_world(data)
    log = SourceLog(world.events)
    point = world.slot("p.mail0")
    before, after = gold_at(world, log, point, FORK), gold_at(world, log, point, world.end)
    assert (before.value, after.value) == ("2001-05-05 21:00", "2001-05-10 12:00")
    assert fallback(world, log, point, world.end) == (after.value, after.deps)
    old = [Citation("mail:11", 1, "Date: 2001-05-05 21:00")]
    assert check(world, log, point, FORK, before.value, old).ok
    late = check(world, log, point, world.end, before.value, old)  # the quote is still there
    assert not late.ok and late.reason == "not the newest record"
    snap = log.snapshot(FORK)
    assert len(scope_members("r_awaiting_reply", snap, FORK, "v1")) == len(snap.all())
    assert len(scope_members("r_frequent_sender", snap, FORK, "v1")) == 5
    assert "14d" in scope_predicate("r_frequent_sender")


def test_statements_and_requests(data: Any) -> None:
    for k, d in REAL_DEFS.items():
        assert d.v1 != d.v2 and statement(k, "v1") != statement(k, "v2")
        assert "{" not in statement(k, "v1")
    world = make_world(data)
    slot = world.slot("k.r_frequent_sender")
    for request in (program_request(world, slot, FORK), rule_request(world, slot, FORK)):
        text = request["messages"][1]["content"]
        assert statement("r_frequent_sender", "v1") in text and "direction (str" in text


def test_a_rule_runs_on_real_records(data: Any) -> None:
    world = make_world(data)
    log = SourceLog(world.events)
    code = (
        "def derive(records, as_of):\n"
        "    lo = parse_ts(as_of) - timedelta(days=14)\n"
        "    return [r['object_id'] for r in records\n"
        "            if r['direction'] == 'received' and parse_ts(r['sent']) >= lo]"
    )
    ok, members, _ = run_rule(code, log, world.slot("k.r_frequent_sender"), FORK)
    assert ok and members == scope_members("r_frequent_sender", log.snapshot(FORK), FORK, "v1")


def test_branches(data: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "enron_03.json").write_text(json.dumps(data))
    monkeypatch.setenv("MEMSHIFT_REAL_DIR", str(tmp_path))
    natural = generate_branch(3, "natural", {"real": "enron"})
    shifted = generate_branch(3, "def", {"real": "enron"})
    assert natural.events == shifted.events and natural.world_id == "enron03"
    assert len(natural.kappa_log) == 6 and len(shifted.kappa_log) == 9
    with pytest.raises(ValueError, match="src"):
        generate_branch(3, "src", {"real": "enron"})


def test_issue_history_replays() -> None:
    def ev(kind: str, day: int, **kw: Any) -> dict[str, Any]:
        return {"__typename": kind, "createdAt": f"2026-05-{day:02d}T10:00:00Z", **kw}

    issue = {
        "number": 7,
        "title": "new title",
        "createdAt": "2026-05-01T10:00:00Z",
        "author": None,
        "body": None,
        "timelineItems": {
            "nodes": [
                ev("LabeledEvent", 1, label={"name": "bug"}),
                ev("AssignedEvent", 2, assignee={"login": "kim"}),
                ev("RenamedTitleEvent", 3, previousTitle="old title", currentTitle="new title"),
                ev("ClosedEvent", 4),
                ev("ReopenedEvent", 5),
                ev("UnlabeledEvent", 6, label={"name": "bug"}),
                ev("ClosedEvent", 30),
            ]
        },
    }
    rows = issue_events(issue, datetime(2026, 4, 1), datetime(2026, 5, 20))
    assert [r[2] for r in rows] == [1, 2, 3, 4, 5, 6]
    states = [r[3] for r in rows]
    assert states[0]["labels"] == ["bug"] and states[0]["author"] == "ghost"
    assert [s["title"] for s in states[1:3]] == ["old title", "new title"]
    assert [s["state"] for s in states[2:5]] == ["open", "closed", "open"]
    assert states[3]["closed"] == "2026-05-04 10:00" and states[4]["closed"] is None
    assert states[-1]["labels"] == [] and states[-1]["assignees"] == ["kim"]


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        ('"Roy, Bob J" <bob@x.com>', "Bob J Roy"),
        ("Ann Lee", "Ann Lee"),
        ("Cal Fox/ABC/XYZ@XYZ", "Cal Fox"),
        ("", "a@x.com"),
    ],
)
def test_names(raw: str, name: str) -> None:
    assert clean_name(raw, "a@x.com") == name


def test_mailbox_directions_and_fork() -> None:
    base = datetime(2000, 1, 3)
    rows = [
        {
            "id": f"{w}-{i}",
            "ts": base + timedelta(weeks=w, hours=i),
            "addr": "ann@x.com",
            "xfrom": "Ann Lee",
            "to": [ME],
            "subject": "",
            "body": "",
            "sent_folder": False,
        }
        for w in range(60)
        for i in range(3 if 20 <= w < 40 else 1)
    ]
    rows.append({**rows[0], "id": "s", "addr": ME, "xfrom": "Me", "sent_folder": True})
    got = mailbox(rows)
    assert got is not None
    msgs, low, fork = got
    assert low == 3 and base + timedelta(weeks=28) <= fork <= base + timedelta(weeks=32)
    assert {m["direction"] for m in msgs} == {"received"}  # the sent one is before the start
