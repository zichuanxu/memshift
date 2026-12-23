"""Detection rules written by a model (`holdmem.rule`, the B1_rule cells of E1), per model.

For each branch and item class: the metrics of every cell (`analysis.e1.cell_metrics`), the share of
unchanged items that were right before the shift and the share of these that stay right, the
invalidations over the four checkpoints (each one re-derivation), what the rules did, and
world-clustered paired contrasts on Update (changed items) and Stability (unchanged items):

  rule_minus_source_D<d>   the rule key against the source key at the same D
  rule_minus_gold_D<d>     the rule key against the oracle key at the same D
  B_rule_D<d>, B_source_D<d>, B_gold_D<d>   each key against no key at the same D
  BxD_<key>_D<d>           [B effect at D=<d>] - [B effect at D=0]; d is s (programs) or 1
  both_minus_none          (programs, rules) against (D=0, B=0): both fixes written by the model
  both_minus_exact         (programs, rules) against (exact recomputation, oracle key)
  checked_minus_none, checked_minus_exact   the same two with value-checked programs
  check_<key>              value-checked programs against the writer's programs at the same key

D is 0, s (the writer's programs), sv (value-checked programs) or 1 (exact recomputation).

    python -m memshift.analysis.rules --out /tmp/ds_syn runs/e1_vcheck_test_ds_*

Its `analysis/rules.json` is the block `ds_syn.json` of `runs/stage11_programkey`. The other blocks
come from `e1_vcheck_test_qwen_*` (`qw_syn`), `e1_vcheck_fresh*_qwen_*` (`qw_rep`) and
`e1_vcheck_real_*` (`*_git`, `*_enr`).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from memshift.analysis.e1 import (
    ITEM_CLASSES,
    Cond,
    Row,
    _by_world,
    _diff,
    _vec,
    cell_metrics,
    item_table,
    load,
)
from memshift.analysis.stage import write_stage_manifest
from memshift.experiments.common import read_jsonl
from memshift.scoring.stats import paired_diff, world_bootstrap

KEYS = ("source", "gold", "rule")
DS = ("0", "s", "sv", "1")
CLASSES: dict[str, tuple[str, ...]] = {
    "all": ("",),
    **ITEM_CLASSES,
    "other": ("c.", "s.", "t.", "a.", "p.", "u."),  # every item that is not a definition
}


def cell(d: str, key: str | None) -> str:
    tag = f"D1{d}" if d.startswith("s") else f"D{d}"
    return f"holdmem_{tag}B1_{key}" if key else f"holdmem_{tag}B0"


def contrasts(rows: list[Row], branch: str, prefixes: tuple[str, ...]) -> dict[str, Any]:
    present = {r["system"] for r in rows}
    out: dict[str, Any] = {}

    def of(cls: tuple[str, ...], changed: bool) -> Cond:
        return lambda r: r["changed"] == changed and str(r["fact_id"]).startswith(cls)

    for metric, changed in (("update", True), ("stability", False)):
        cond = of(prefixes, changed)
        v = {c: _vec(rows, c, branch, "cv", cond) for c in sorted(present)}

        def put(name: str, a: str, b: str, v: Any = v, metric: str = metric) -> None:
            if a in v and b in v:
                out[f"{metric}_{name}"] = paired_diff(v[a], v[b]).to_json()

        for d in DS:
            put(f"rule_minus_source_D{d}", cell(d, "rule"), cell(d, "source"))
            put(f"rule_minus_gold_D{d}", cell(d, "rule"), cell(d, "gold"))
            for key in KEYS:
                put(f"B_{key}_D{d}", cell(d, key), cell(d, None))
        for d in DS[1:]:
            for key in KEYS:
                four = [cell(d, key), cell(d, None), cell("0", key), cell("0", None)]
                if all(c in v for c in four):
                    a, b, c0, d0 = (v[c] for c in four)
                    out[f"{metric}_BxD_{key}_D{d}"] = paired_diff(
                        _diff(a, b), _diff(c0, d0)
                    ).to_json()
        put("both_minus_none", cell("s", "rule"), cell("0", None))
        put("both_minus_exact", cell("s", "rule"), cell("1", "gold"))
        put("checked_minus_none", cell("sv", "rule"), cell("0", None))
        put("checked_minus_exact", cell("sv", "rule"), cell("1", "gold"))
        put("check_B0", cell("sv", None), cell("s", None))
        for key in KEYS:
            put(f"check_{key}", cell("sv", key), cell("s", key))
    return out


def start(rows: list[Row], system: str, branch: str) -> dict[str, Any]:
    """The unchanged items, split by the shared snapshot: the share answered correctly before the
    shift (`StartRight`) and, of these, the share still answered correctly (`Kept`)."""
    rs = [r for r in rows if r["system"] == system and r["branch"] == branch]
    return {
        "StartRight": world_bootstrap(
            _by_world(rs, "cv_pre", lambda r: not r["changed"] and r["cv"] is not None)
        ).to_json(),
        "Kept": world_bootstrap(
            _by_world(rs, "cv", lambda r: not r["changed"] and bool(r["cv_pre"]))
        ).to_json(),
    }


def missed_last(data: dict[str, list[Row]], branch: str, prefixes: tuple[str, ...]) -> Row:
    """Per cell with a key: the share of changed item-times that the cell did not invalidate after
    their gold value last changed, up to the checkpoint (m of the paper's Eq. 1)."""
    gold: dict[tuple[str, str], list[tuple[int, str, Any]]] = defaultdict(list)
    for p in data["probes"]:
        if p["branch"] == branch and p["fact_id"].startswith(prefixes):
            value = (p["gold_value"], p["gold_status"])
            gold[p["world_id"], p["fact_id"]].append((p["tags"]["k"], p["as_of"], value))
    spans: list[tuple[str, str, str, str]] = []  # world, item, start of the interval, checkpoint
    for (w, f), ps in gold.items():
        ps.sort()
        for i in range(1, len(ps)):
            if ps[i][2] != ps[0][2]:
                j = max(j for j in range(1, i + 1) if ps[j][2] != ps[j - 1][2])
                spans.append((w, f, ps[j - 1][1], ps[i][1]))
    seen: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    systems = set()
    for it in data["items"]:
        if it["branch"] == branch and "B1_" in it["system"]:
            systems.add(it["system"])
            seen[it["system"], it["world_id"], it["slot_id"]] += [
                h["ts"] for h in it["history"] if h["event"] == "invalidate"
            ]
    out: Row = {}
    for s in sorted(systems):
        by_world: dict[str, list[float]] = defaultdict(list)
        for w, f, lo, hi in spans:
            by_world[w].append(float(not any(lo < ts <= hi for ts in seen[s, w, f])))
        out[s] = {"MissedLast": world_bootstrap(by_world).to_json()}
    return out


def selected(data: dict[str, list[Row]], branch: str, prefixes: tuple[str, ...]) -> Row:
    """Per cell: the share of the items changed at the last checkpoint for which the writer's input
    of a stored item held every record that the gold value depends on."""
    gold: dict[tuple[str, str], dict[int, Row]] = defaultdict(dict)
    for p in data["probes"]:
        if p["branch"] == branch and p["fact_id"].startswith(prefixes):
            gold[p["world_id"], p["fact_id"]][p["tags"]["k"]] = p
    read: dict[tuple[str, str, str], list[set[str]]] = defaultdict(list)
    for it in data["items"]:
        if it["branch"] == branch:
            ids = {r[0] for r in it.get("readset") or ()}
            read[it["system"], it["world_id"], it["slot_id"]].append(ids)
    out: Row = {}
    for s in sorted({k[0] for k in read}):
        by_world: dict[str, list[float]] = defaultdict(list)
        for (w, slot), ps in gold.items():
            first, last = ps[0], ps[max(ps)]
            deps = {d[0] for d in last["deps"]}
            if deps and any(first[f] != last[f] for f in ("gold_value", "gold_status")):
                by_world[w].append(float(any(deps <= ids for ids in read[s, w, slot])))
        out[s] = {"Selected": world_bootstrap(by_world).to_json()}
    return out


def rederivations(run_dirs: list[Path]) -> dict[str, dict[str, dict[str, int]]]:
    """Per branch and cell: the invalidations over the four checkpoints, summed over the worlds, and
    how many of them the cell's program could not repair."""
    out: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"invalidated": 0, "unverifiable": 0})
    )
    for d in run_dirs:
        for r in read_jsonl(d / "maintenance.jsonl"):
            for f in ("invalidated", "unverifiable"):
                out[r["branch"]][r["system"]][f] += r[f]
    return {b: dict(v) for b, v in out.items()}


def rule_stats(run_dirs: list[Path]) -> dict[str, dict[str, int]]:
    """What the rules did, per branch: one D per world (every D runs the same rules)."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for d in run_dirs:
        for s in read_jsonl(d / "world_summaries.jsonl"):
            for branch, b in s["branches"].items():
                stats = list((b.get("rules") or {}).values())
                if any(x != stats[0] for x in stats[1:]):
                    raise ValueError(f"{d.name} seed {s['seed']} {branch}: rules differ across D")
                for k, n in stats[0].items() if stats else ():
                    out[branch][k] += n
    return {b: dict(v) for b, v in out.items()}


def analyse(run_dirs: list[Path]) -> dict[str, Any]:
    data = load(*run_dirs)
    seen = [(s["seed"], b) for d in run_dirs for s in read_jsonl(d / "world_summaries.jsonl")
            for b in s["branches"]]  # fmt: skip
    if len(seen) != len(set(seen)):
        raise ValueError("a world and branch appear in two runs")
    rows = item_table(data)
    branches = sorted({r["branch"] for r in rows})
    systems = sorted({r["system"] for r in rows})
    out: dict[str, Any] = {
        "worlds": sorted({r["world_id"] for r in rows}),
        "systems": systems,
        "rederivations": rederivations(run_dirs),
        "rules": rule_stats(run_dirs),
        "cells": {},
        "contrasts": {},
    }
    for branch in branches:
        out["cells"][branch] = {
            cls: {
                s: {
                    **cell_metrics([r for r in rows if r["fact_id"].startswith(p)], s, branch),
                    **start([r for r in rows if r["fact_id"].startswith(p)], s, branch),
                }
                for s in systems
            }
            for cls, p in CLASSES.items()
        }
        for cls, p in CLASSES.items():
            for extra in (missed_last(data, branch, p), selected(data, branch, p)):
                for s, e in extra.items():
                    out["cells"][branch][cls][s] |= e
        out["contrasts"][branch] = {cls: contrasts(rows, branch, p) for cls, p in CLASSES.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = analyse(a.runs)
    (a.out / "analysis").mkdir(parents=True, exist_ok=True)
    (a.out / "analysis" / "rules.json").write_text(json.dumps(res, indent=1))
    write_stage_manifest(a.out, "rules", a.runs, {"worlds": len(res["worlds"])})
    print(a.out)
