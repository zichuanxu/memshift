"""`analysis.paper_programkey`: the numbers land in the right macros and rows, and a block that is
not there shows as missing instead of a number."""

from typing import Any

from memshift.analysis.paper_data import MISSING
from memshift.analysis.paper_programkey import BOTH, EXACT, KEY, NONE, PROG, files, numbers


def est(x: float, n: int = 100) -> dict[str, Any]:
    return {"est": x, "lo": x - 0.01, "hi": x + 0.01, "n_items": n}


def block(branches: tuple[str, ...], shift: float) -> dict[str, Any]:
    cells = {
        c: {"Update": est(u + shift), "MissedLast": est(0.02), "Stability": est(0.9)}
        for c, u in ((NONE, 0.1), (KEY, 0.2), (PROG, 0.3), (BOTH, 0.7), (EXACT, 0.8))
    }
    diffs = {"update_BxD_rule_Dsv": est(-0.05), "update_B_rule_D0": est(0.1)}
    return {
        "cells": {b: {c: cells for c in ("all", "definition", "other")} for b in branches},
        "contrasts": {b: {c: diffs for c in ("all", "definition", "other")} for b in branches},
        "rederivations": {
            b: {KEY: {"invalidated": 40}, "holdmem_D0B1_source": {"invalidated": 100}}
            for b in branches
        },
    }


SYN, REAL = ("src", "def", "orphan"), ("natural", "def")


def test_numbers_come_from_their_block() -> None:
    m = numbers({"ds_syn": block(SYN, 0.0), "qw_syn": block(SYN, 0.05)})
    assert (m["PKDsSrcNoneEst"], m["PKQwSrcNoneEst"]) == (r"10.0\%", r"15.0\%")
    assert m["PKDsDelBothEst"] == r"70.0\%"
    assert m["PKDsDefBxDEst"] == r"$-$5.0\,pp"  # a negative interaction keeps its sign
    assert m["PKMissedMax"] == r"2.0\%"
    assert (m["PKSavedMin"], m["PKSavedMax"]) == (r"60\%", r"60\%")
    assert m["PKDsGitBoth"] == MISSING


def test_a_missing_block_is_marked_in_every_table() -> None:
    out = files({"ds_syn": block(SYN, 0.0), "ds_git": block(REAL, 0.0)})
    rows = [r for r in out["tab_programkey.tex"].split("\n") if r.startswith(("source", "GitHub"))]
    assert rows[0].startswith(r"source revision & 10.0 & 70.0 & 80.0 & $-$5.0 &")
    assert all(r.count(MISSING) == 4 for r in rows)  # Qwen is not staged
    assert numbers({})["PKMissedMax"] == MISSING
