"""`analysis.rules`: missed changes counted from the last change of the gold value, and what the
shared snapshot had right."""

from typing import Any

from memshift.analysis.rules import missed_last, selected, start

DAYS = ("2026-10-01", "2026-10-08", "2026-10-15", "2026-10-29")


def probes(fact: str, values: str) -> list[dict[str, Any]]:
    return [
        {
            "world_id": "w1",
            "branch": "src",
            "fact_id": fact,
            "gold_value": v,
            "gold_status": "answer",
            "as_of": f"{day}T00:00",
            "tags": {"k": k},
        }
        for k, day, v in zip((0, 1, 2, 4), DAYS, values, strict=True)
    ]


def item(fact: str, *invalidated: str) -> dict[str, Any]:
    history = [{"ts": f"{d}T00:00", "event": "invalidate"} for d in invalidated]
    key = {"world_id": "w1", "branch": "src", "slot_id": fact, "system": "holdmem_D0B1_rule"}
    return {**key, "history": history}


def test_a_change_is_missed_unless_invalidated_after_it() -> None:
    # k.a changes at k=1 and again at k=4; k.b never changes; k.c changes and returns
    data = {
        "probes": probes("k.a", "xyyz") + probes("k.b", "xxxx") + probes("k.c", "xyxx"),
        "items": [item("k.a", DAYS[1]), item("k.b"), item("k.c")],
    }
    est = missed_last(data, "src", ("k.",))["holdmem_D0B1_rule"]["MissedLast"]
    # changed: k.a at 1, 2 (caught) and 4 (missed: the invalidation came before), k.c at 1 (missed)
    assert (est["est"], est["n_items"]) == (0.5, 4)
    late = {**data, "items": [item("k.a", DAYS[1], DAYS[3]), item("k.c", DAYS[1])]}
    assert missed_last(late, "src", ("k.",))["holdmem_D0B1_rule"]["MissedLast"]["est"] == 0.0


def test_kept_counts_only_what_was_right_at_the_start() -> None:
    base = {"world_id": "w1", "branch": "src", "system": "s", "fact_id": "k.a"}
    flags = [(False, True, True), (False, True, False), (False, False, True), (True, True, False)]
    rows = [
        {**base, "k": i, "changed": c, "cv_pre": p, "cv": v} for i, (c, p, v) in enumerate(flags)
    ]
    out = start(rows, "s", "src")
    assert (out["StartRight"]["est"], out["StartRight"]["n_items"]) == (2 / 3, 3)
    assert (out["Kept"]["est"], out["Kept"]["n_items"]) == (0.5, 2)


def test_selected_needs_every_gold_record_in_one_stored_item() -> None:
    def asked(fact: str, last: str, *deps: str) -> list[dict[str, Any]]:
        return [{**p, "deps": [[d, 1] for d in deps]} for p in probes(fact, "xxx" + last)]

    def stored(fact: str, *read: str) -> dict[str, Any]:
        return {**item(fact), "readset": [[r, 1] for r in read]}

    data = {
        "probes": asked("k.a", "y", "r1", "r2") + asked("k.b", "y", "r1") + asked("k.c", "x", "r9"),
        "items": [
            stored("k.a", "r1"),
            stored("k.a", "r2"),  # the two records are never in one input
            stored("k.b", "r1", "r3"),
            stored("k.c"),  # unchanged, so not counted
        ],
    }
    est = selected(data, "src", ("k.",))["holdmem_D0B1_rule"]["Selected"]
    assert (est["est"], est["n_items"]) == (0.5, 2)
