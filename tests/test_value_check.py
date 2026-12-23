"""The D1sv cells: a program must return the value that the writer quoted from a record."""

import json
import re
from datetime import timedelta
from typing import Any

import pytest

from memshift.experiments.common import world_params
from memshift.experiments.e1 import parse_cell
from memshift.gen.shifts import generate_branch
from memshift.gen.state import SourceLog
from memshift.holdmem.program import NOT_REPRODUCED, program_request, synthesise_checked
from memshift.holdmem.system import CellConfig, HoldMem
from memshift.llm import LLMResult
from tests.fakes import _REC
from tests.test_program import code
from tests.test_synth import ProgramLLM

NEWEST = code("return max(records, key=lambda r: r['updated'])['due']")


def by_title(title: str) -> str:
    find = f"due = [r['due'] for r in records if r['title'] == {title!r}]"
    return code(f"{find}\nreturn due[0] if due else None")


class Stub:
    """Answers with the given programs in turn (the last one again after that)."""

    def __init__(self, *programs: str):
        self.programs = programs
        self.requests: list[dict[str, Any]] = []

    def complete(self, **request: Any) -> LLMResult:
        self.requests.append(request)
        src = self.programs[min(len(self.requests), len(self.programs)) - 1]
        key = f"k{len(request['messages'])}"
        return LLMResult(json.dumps({"code": src}), 10, 1, 0.0, False, "stop", key)


class QuotingLLM(ProgramLLM):
    """Writes every task's due date with a quote of its record; counts the programs sent back."""

    sent_back = 0

    def complete(self, messages: Any, max_tokens: int = 512, schema: Any = None, purpose: str = ""):
        prompt = messages[-1]["content"]
        self.sent_back += purpose == "program_check"
        task = re.search(r"the due date of the task '(.+?)'", prompt)
        if purpose == "write" and task:
            for oid, rev, text in _REC.findall(prompt):
                due = re.search(r"Due: (\S+)", text)
                if due and f"Task: {task.group(1)}\n" in text:
                    cite = {"object_id": oid, "revision": int(rev), "quote": due.group(0)}
                    body = {"value": due.group(1), "statement": "It is due.", "citations": [cite]}
                    return LLMResult(json.dumps(body), 100, 20, 0.0, False, "stop", "k")
        return super().complete(messages, max_tokens, schema, purpose)


@pytest.fixture(scope="module")
def setup() -> tuple[Any, SourceLog, Any, Any]:
    world = generate_branch(0, "orphan")
    log = SourceLog(world.events)
    snap = log.snapshot(world.fork)
    tasks = snap.by_source("tasks")
    newest = max(tasks, key=lambda o: o.updated).payload["due"]
    titles = [o.payload["title"] for o in tasks]
    slot, task = next(
        (s, o)
        for s in world.slots
        for o in tasks
        if s.subject == o.object_id and s.kind == "task_due" and o.payload["due"] != newest
        if titles.count(o.payload["title"]) == 1
    )
    return world, log, slot, task


def test_names_and_tokens() -> None:
    assert CellConfig(1, 0, synth=True, checked=True).name == "holdmem_D1svB0"
    assert parse_cell("D1svB1_rule") == CellConfig(1, 1, "rule", synth=True, checked=True)
    assert parse_cell("D1svB1_rule").name == "holdmem_D1svB1_rule"
    for bad in ({}, {"synth": True, "ra": True}, {"synth": True, "feedback": True}):
        with pytest.raises(ValueError):
            CellConfig(1, 1, "source", checked=True, **bad)


def test_a_program_that_reads_another_record_goes_back(setup: Any) -> None:
    world, log, slot, task = setup
    due, title = task.payload["due"], task.payload["title"]
    stub: Any = Stub(NEWEST, by_title(title), NEWEST)
    kept: dict[Any, Any] = {}
    out = synthesise_checked(stub, world, log, slot, world.fork, (due, task.object_id), kept)
    assert out.ok and out.value == due
    assert out.value_check == {"quoted": True, "rounds": 1, "accepted": True}
    assert stub.requests[0] == program_request(world, slot, world.fork)  # D1s's own request
    assert stub.requests[1]["purpose"] == "program_check"
    turn = stub.requests[1]["messages"][-1]["content"]
    assert task.object_id in turn and due not in turn  # the record is named, its value is not
    # without a quoted value the accepted program runs, and nothing is sent back
    later = synthesise_checked(stub, world, log, slot, world.fork, None, kept)
    assert (later.ok, later.value, len(stub.requests)) == (True, due, 3)


def test_a_program_that_never_reproduces_the_value_is_a_failed_program(setup: Any) -> None:
    world, log, slot, task = setup
    quoted = (task.payload["due"], task.object_id)
    stub: Any = Stub(NEWEST)
    kept: dict[Any, Any] = {}
    out = synthesise_checked(stub, world, log, slot, world.fork, quoted, kept)
    assert (out.ok, out.value, out.error) == (False, None, NOT_REPRODUCED)
    assert len(stub.requests) == 3  # the program and two rounds
    for q in (quoted, None):  # rejected: it stays so, and is not sent back again
        out = synthesise_checked(stub, world, log, slot, world.fork, q, kept)
        assert not out.ok and out.value_check is not None and out.value_check["rounds"] == 0
    assert len(stub.requests) == 5


def test_without_a_quoted_value_the_program_is_used_as_it_is(setup: Any) -> None:
    world, log, slot, _ = setup
    stub: Any = Stub(NEWEST)
    out = synthesise_checked(stub, world, log, slot, world.fork, None, {})
    assert out.ok and len(stub.requests) == 1
    assert out.value_check == {"quoted": False, "rounds": 0, "accepted": None}


class HonestLLM(QuotingLLM):
    """Says that a task without a record has no due date, and writes a program that finds a task by
    its title."""

    def complete(self, messages: Any, max_tokens: int = 512, schema: Any = None, purpose: str = ""):
        task = re.search(r"the due date of the task '(.+?)'", messages[-1]["content"])
        if task and purpose == "program":
            body = json.dumps({"code": by_title(task.group(1))})
            return LLMResult(body, 10, 1, 0.0, False, "stop", task.group(1))
        res = super().complete(messages, max_tokens, schema, purpose)
        if task and purpose == "write" and "It is due." not in res.text:
            body = json.dumps({"value": None, "statement": "No record has it.", "citations": []})
            return LLMResult(body, 100, 20, 0.0, False, "stop", "k")
        return res


def test_the_writer_s_statement_stands_when_its_program_agrees() -> None:
    world = generate_branch(0, "orphan")
    log = SourceLog(world.events)
    slots = {s.slot_id: s for s in world.slots if s.kind == "task_due"}
    llm: Any = HonestLLM(default=code("return None"))
    t1 = world.fork + timedelta(weeks=1)
    kept = {}
    for checked in (False, True):
        cfg = CellConfig(1, 1, "source", synth=True, checked=checked)
        hm = HoldMem(world, log, cfg, llm, "w")
        hm.workers = 8
        hm.build(world.fork - timedelta(minutes=1))
        hm.maintain(t1)
        kept[checked] = {i.slot_id: i for i in hm.items.values() if i.slot_id in slots}
    live = {o.object_id for o in log.snapshot(t1).by_source("tasks")}
    deleted = [s for s, slot in slots.items() if slot.subject not in live]
    assert deleted
    for s in deleted:
        template, own = kept[False][s], kept[True][s]
        assert template.eval_value is None and own.eval_value is None  # the same value
        assert "there is no current value" in template.s_k
        assert "No record has it." in own.s_k  # the writer's statement is kept
        assert own.det is not None and own.det["check"] == "pass"


def test_the_store_checks_quoted_items_only() -> None:
    world = generate_branch(11, "def", world_params(3))
    log = SourceLog(world.events)
    t0, t1 = world.fork - timedelta(minutes=1), world.fork + timedelta(weeks=1)
    llm: Any = QuotingLLM(default=code("return None"))
    stores = []
    for checked in (False, True):
        hm = HoldMem(world, log, CellConfig(1, 1, "source", synth=True, checked=checked), llm, "w")
        hm.workers = 8
        hm.build(t0)
        stores.append({i.slot_id: (i.s_k, i.status) for i in hm.items.values()})
    assert stores[0] == stores[1]  # the pre-shift snapshot is the shared one
    hm.maintain(t1)
    checked_writes = []
    for item in hm.items.values():
        for h in item.history:
            assert ("value_check" in h) == (h["event"] != "invalidate" and item.slot_id[0] != "k")
            if h.get("value_check", {}).get("quoted"):
                checked_writes.append((item.slot_id[0], h["value_check"]["accepted"]))
    assert checked_writes and set(checked_writes) == {("t", False)}  # `return None` never passes
    assert llm.sent_back == 2 * len({i.slot_id for i in hm.items.values() if i.slot_id[0] == "t"})
