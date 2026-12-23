"""Writer-authored detection rules: which records a stored item depends on.

The source-epoch key of B=1 moves whenever any record of an item's declared sources changes. A
detection rule replaces it by a program the writer model writes: `derive(records, as_of)` over the
structured records of the item's declared sources returns the ids of the records the value depends
on, and the key holds those ids with their revisions. The item is derived again when that set
changes (a record enters, leaves or is revised, including by a time window that slides with
`as_of`) or when the definition version changes.

As with the programs of `holdmem.program`, the request depends only on the item description, its
value type, the definition statement in effect and the declared sources, never on world data, and
the rule runs in the restricted interpreter of `holdmem.sandbox`.

Execution feedback: a rule that fails (no code, a sandbox error, a timeout, or a value that is not
a list of str) goes back to the writer with the interpreter's message, at most FEEDBACK_ROUNDS
times per check, in the conversation of `program.feedback_request`. The first rule that runs is
used, and a corrected rule is kept for the item's later checks (`kept`).

A rule that still fails, or that selects no live record, says nothing about the item, so the key
falls back to the source epochs at that time: a broken rule costs re-derivations, it does not hide a
change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from memshift.gen.model import Slot, World
from memshift.gen.state import SourceLog
from memshift.holdmem.program import (
    FEEDBACK_ROUNDS,
    NO_CODE,
    PROGRAM_SCHEMA,
    TOOLBOX,
    _run_cached,
    extract_code,
    feedback_request,
    fields_text,
)
from memshift.holdmem.writer import CUT_OFF, VALUE_FORMAT
from memshift.llm import LLMClient, LLMResult

MAX_TOKENS = 3000
NOTHING_SELECTED = "no live record selected"
CUT_OFF_REPLY = (
    "the reply was cut off at the output limit before the JSON object ended; write a shorter "
    "function without comments"
)

SYSTEM = (
    "You maintain a personal knowledge store for one person (called 'the user'). You write small, "
    "deterministic Python functions that select the source records one stored knowledge item "
    "depends on."
)

TASK = (
    "The value of this item is stored, and it is computed again only when the records it depends "
    "on change. Task: write a Python function `def derive(records, as_of):` that returns the "
    'records the value depends on as of `as_of` (a string "YYYY-MM-DD HH:MM"), given `records`, '
    "one flat list of dicts: the live records of the declared sources at that time, one source "
    "after the other in the order listed above, oldest `updated` first within a source (a deleted "
    "record is no longer in the list). "
    "It must return a Python list with the object_id of each such record. The value is computed "
    "again whenever this list changes or a record in it is revised. Include every record that "
    "could change the value, also a record that is considered but does not end up in the value: a "
    "missing record leaves a wrong value in the store. Leave out every record that cannot change "
    "the value: an unneeded record causes a needless computation. Return the ids only, do not "
    "compute the value. Write the code without comments. {toolbox} "
    'Reply with JSON only: {{"code": "<the Python source of the function and any helpers>"}}.'
)


def rule_request(world: World, slot: Slot, t: datetime) -> dict[str, Any]:
    """Writer request for the item's detection rule. `t` only selects the definition version."""
    lines = [
        f"Knowledge item: {slot.description}",
        f"Value format: {VALUE_FORMAT[slot.vtype]}",
    ]
    if slot.kappa_id:
        ver = world.kappa_version(slot.kappa_id, t)
        stmt = world.kappa_defs[slot.kappa_id][ver].statement
        lines.append(f"Definition in effect ({slot.kappa_id} {ver}): {stmt}")
    lines += [
        "",
        f"Declared sources: {', '.join(slot.sources)}",
        fields_text(slot.sources),
        "",
        TASK.format(toolbox=TOOLBOX),
    ]
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "max_tokens": MAX_TOKENS,
        "schema": PROGRAM_SCHEMA,
        "purpose": "rule",
    }


@dataclass
class RuleOutcome:
    ok: bool  # a rule ran and selected at least one live record
    members: list[tuple[str, int]]  # the selected live records with their revisions
    error: str  # why the key falls back to the source epochs ("" when ok)
    key: str  # cache key of the rule request
    rounds: int  # feedback requests sent at this check
    first_tokens: int  # prompt and completion tokens of the rule request
    feedback_tokens: int  # of this check's feedback requests


def run_rule(code: str, log: SourceLog, slot: Slot, t: datetime) -> tuple[bool, list[Any], str]:
    """Run a rule on the records live at t: (ok, (object id, revision) of the live records it
    selects, error). Ids that name no live record are dropped."""
    ok, value, error, _ = _run_cached(code, log, slot, t)
    if not ok:
        return False, [], error
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return False, [], "type mismatch: a rule returns a list of str"
    snap = log.snapshot(t)
    members = sorted((i, o.revision) for i in set(value) if (o := snap.get(i)) is not None)
    return (True, members, "") if members else (False, [], NOTHING_SELECTED)


def _attempt(
    res: LLMResult, log: SourceLog, slot: Slot, t: datetime
) -> tuple[bool, list[Any], str]:
    code = extract_code(res)
    if code is None:
        return False, [], CUT_OFF_REPLY if res.finish_reason in CUT_OFF else NO_CODE
    return run_rule(code, log, slot, t)


def detect(
    llm: LLMClient,
    world: World,
    log: SourceLog,
    slot: Slot,
    t: datetime,
    kept: dict[tuple[str, str], LLMResult] | None = None,
) -> RuleOutcome:
    """The item's rule from the writer, run on the records live at t, with execution feedback.
    `kept` holds the corrected rules per (slot, rule request) and is updated in place."""
    kept = {} if kept is None else kept
    request = rule_request(world, slot, t)
    first = llm.complete(**request)
    spent = 0
    res = kept.get((slot.slot_id, first.key), first)
    ok, members, error = _attempt(res, log, slot, t)
    rounds = 0
    while not ok and error != NOTHING_SELECTED and rounds < FEEDBACK_ROUNDS:
        res = llm.complete(
            **{**feedback_request(request, res.text, error), "purpose": "rule_feedback"}
        )
        spent += res.prompt_tokens + res.completion_tokens
        rounds += 1
        ok, members, error = _attempt(res, log, slot, t)
        if ok or error == NOTHING_SELECTED:
            kept[slot.slot_id, first.key] = res
    return RuleOutcome(
        ok, members, error, first.key, rounds, first.prompt_tokens + first.completion_tokens, spent
    )
