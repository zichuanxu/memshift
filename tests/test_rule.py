"""Detection rules written by a model (`holdmem.rule`): the request, the run, the fallback."""

import json
from datetime import timedelta
from typing import Any

import pytest

from memshift.gen.kappa import scope_members
from memshift.gen.shifts import generate_branch
from memshift.gen.state import SourceLog
from memshift.holdmem.rule import NOTHING_SELECTED, detect, rule_request, run_rule
from memshift.holdmem.system import CellConfig, HoldMem
from memshift.llm import LLMResult

OPEN_TASKS = """
def derive(records, as_of):
    today = as_of[:10]
    return [r["object_id"] for r in records if r["status"] == "open" and r["due"] < today]
"""


@pytest.fixture(scope="module")
def setup() -> tuple[Any, SourceLog, Any]:
    world = generate_branch(0, "src")
    slot = next(s for s in world.slots if s.kappa_id == "overdue_task")
    return world, SourceLog(world.events), slot


class Stub:
    """Answers with the given replies in turn (the last one again after that)."""

    def __init__(self, *texts: str, finish: str = "stop"):
        self.texts = texts
        self.finish = finish
        self.requests: list[dict[str, Any]] = []

    def complete(self, **request: Any) -> LLMResult:
        self.requests.append(request)
        text = self.texts[min(len(self.requests), len(self.texts)) - 1]
        return LLMResult(text, 1, 1, 0.0, False, self.finish, f"k{len(request['messages'])}")


def code(text: str) -> str:
    return json.dumps({"code": text})


def test_rule_selects_the_scope_with_revisions(setup: Any) -> None:
    world, log, slot = setup
    t = world.fork + timedelta(weeks=1)
    ok, members, error = run_rule(OPEN_TASKS, log, slot, t)
    assert (ok, error) == (True, "")
    assert members == scope_members("overdue_task", log.snapshot(t), t, "v1")


@pytest.mark.parametrize(
    "rule",
    [
        "def derive(records, as_of):\n    return 1 / 0",
        "def derive(records, as_of):\n    return 'tasks:t001'",
        "def derive(records, as_of):\n    return []",
        "def derive(records, as_of):\n    return ['tasks:none']",
        "def derive(records, as_of:",
    ],
)
def test_a_rule_that_says_nothing_is_not_ok(setup: Any, rule: str) -> None:
    world, log, slot = setup
    ok, members, error = run_rule(rule, log, slot, world.fork)
    assert not ok and members == [] and error


def test_detect_reads_the_reply(setup: Any) -> None:
    world, log, slot = setup
    stub: Any = Stub(code(OPEN_TASKS))
    out = detect(stub, world, log, slot, world.fork)
    assert out.ok and out.members and (out.rounds, len(stub.requests)) == (0, 1)


def test_a_failing_rule_goes_back_and_the_corrected_one_is_kept(setup: Any) -> None:
    world, log, slot = setup
    broken = code("def derive(records, as_of):\n    return missing")
    stub: Any = Stub(broken, code(OPEN_TASKS), broken)
    kept: dict[Any, Any] = {}
    out = detect(stub, world, log, slot, world.fork, kept)
    assert out.ok and out.rounds == 1 and len(kept) == 1
    assert stub.requests[1]["purpose"] == "rule_feedback"
    assert "missing" in stub.requests[1]["messages"][-1]["content"]
    again = detect(stub, world, log, slot, world.fork + timedelta(weeks=1), kept)
    assert again.ok and again.rounds == 0  # the first request again, then the kept rule


def test_feedback_is_bounded_and_names_a_cut_off_reply(setup: Any) -> None:
    world, log, slot = setup
    stub: Any = Stub('{"code": "def', finish="length")
    out = detect(stub, world, log, slot, world.fork)
    assert not out.ok and out.rounds == 2 and len(stub.requests) == 3
    assert "cut off" in stub.requests[1]["messages"][-1]["content"]


def test_an_empty_selection_is_not_sent_back(setup: Any) -> None:
    world, log, slot = setup
    stub: Any = Stub(code("def derive(records, as_of):\n    return []"))
    out = detect(stub, world, log, slot, world.fork)
    assert (out.ok, out.error, out.rounds) == (False, NOTHING_SELECTED, 0)


def test_rule_key_moves_with_the_selection_and_falls_back(setup: Any) -> None:
    world, log, slot = setup
    t0, t1 = world.fork - timedelta(minutes=1), world.fork + timedelta(weeks=8)
    none: Any = None

    def cell(rule: str, d: int = 0) -> HoldMem:
        writer: Any = Stub(code(rule))
        return HoldMem(world, log, CellConfig(d, 1, "rule"), none, "w", rule_writer=writer)

    good = cell(OPEN_TASKS)
    key = good.key_at(slot, [], t0)
    assert key is not None and key["scope"]["n"] == len(
        scope_members("overdue_task", log.snapshot(t0), t0, "v1")
    )
    assert key == cell(OPEN_TASKS, d=1).key_at(slot, [], t0)  # D cannot reach detection
    fixed = cell("def derive(records, as_of):\n    return [records[0]['object_id']]")
    assert fixed.key_at(slot, [], t0) == fixed.key_at(slot, [], t1) != key
    bad = cell("def derive(records, as_of):\n    return 1 / 0")
    source = HoldMem(world, log, CellConfig(0, 1, "source"), none, "w")
    fallback, epochs = bad.key_at(slot, [], t0), source.key_at(slot, [], t0)
    assert fallback is not None and epochs is not None and fallback["scope"] == epochs["scope"]
    assert bad.rule_stats == {"checks": 1, "failed": 1, "selected_none": 0, "feedback": 2}


def test_request_depends_on_the_definition_version_only(setup: Any) -> None:
    world = generate_branch(0, "def")
    slot = next(s for s in world.slots if s.kappa_id in world.params["shift_targets"])
    before = rule_request(world, slot, world.fork - timedelta(days=30))
    assert before == rule_request(world, slot, world.fork - timedelta(minutes=1))
    assert before != rule_request(world, slot, world.fork + timedelta(weeks=1))
