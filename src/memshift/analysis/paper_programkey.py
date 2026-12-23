"""Paper numbers and tables of the program key (`holdmem.rule`, the B1_rule cells) together with the
writer's value-checked programs (D1sv), on the synthetic test worlds and on the worlds of real
records.

Input: `memshift.analysis.rules` output (`rules.json`) per block, read from --analysis-dir as
<block>.json. Blocks: {ds,qw}_{syn,git,enr}: DeepSeek V4.1 Flash or Qwen3.5-9B as writer and reader,
on the synthetic worlds, the GitHub worlds and the Enron worlds; qw_rep: Qwen3.5-9B on the
replication worlds (the value check only). A block that is not there renders as the MISSING marker.

Outputs, in --out:
  programkey_numbers.tex   macros PK<model><data>...: Update of the cells, the interaction, the
                           effect of the key, m (Eq. 1), the re-derivations saved against the source
                           key, the share of unchanged items right at the start and still right, and
                           the effect of the value check
  tab_programkey.tex       body table: Update without and with both fixes, and the interaction
  tab_programkey_bxd.tex   appendix table: the interaction by item class, with intervals
  tab_programkey_full_{ds,qw}.tex  appendix tables: every cell, per model

    python -m memshift.analysis.paper_programkey \
        --analysis-dir runs/stage11_programkey/analysis --out paper/generated
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from memshift.analysis.paper_data import MISSING, read_json
from memshift.analysis.paper_data import get as _get
from memshift.analysis.paper_numbers import _macro, pct, pp
from memshift.analysis.paper_round3b import _Out, _pair
from memshift.analysis.paper_tables import _num

MODULE = "memshift.analysis.paper_programkey"
MODELS = (("ds", "Ds", "DeepSeek V4.1 Flash"), ("qw", "Qw", "Qwen3.5-9B"))
# data tag, block suffix, branch, printed name
DATA = (
    ("Src", "syn", "src", "source revision"),
    ("Def", "syn", "def", "redefinition"),
    ("Del", "syn", "orphan", "deletion"),
    ("Git", "git", "natural", "GitHub"),
    ("Enr", "enr", "natural", "Enron"),
)
REAL_DEF = (
    ("GitDef", "git", "def", "GitHub, redefinition"),
    ("EnrDef", "enr", "def", "Enron, redefinition"),
)
NONE, KEY, PROG, BOTH, EXACT = (
    "holdmem_D0B0",
    "holdmem_D0B1_rule",
    "holdmem_D1svB0",
    "holdmem_D1svB1_rule",
    "holdmem_D1B1_gold",
)
SOURCE = "holdmem_D1svB1_source"
BODY = (("None", NONE), ("Key", KEY), ("Prog", PROG), ("Both", BOTH), ("Exact", EXACT))
FULL = (
    (r"(0,0)", NONE),
    (r"(0,1), program key", KEY),
    (r"($\mathrm{m}$,0)", PROG),
    (r"($\mathrm{m}$,1), source key", SOURCE),
    (r"($\mathrm{m}$,1), program key", BOTH),
    (r"(1,1), oracle key", EXACT),
)
CHECK = (("B0", "Bzero"), ("rule", "Bone"))

Block = Mapping[str, Any] | None


def saved(block: Block, branch: str) -> float | None:
    """The share of the source key's re-derivations that the program key avoids."""
    n = _get(block, "rederivations", branch, KEY, "invalidated")
    of = _get(block, "rederivations", branch, "holdmem_D0B1_source", "invalidated")
    return None if n is None or not of else 1 - n / of


def numbers(blocks: Mapping[str, Block]) -> dict[str, str]:
    out = _Out("PK")
    for m, mt, _ in MODELS:
        for dt, suffix, branch, _ in (*DATA, *REAL_DEF):
            block = blocks.get(f"{m}_{suffix}")
            cells = _get(block, "cells", branch, "all")
            diffs = _get(block, "contrasts", branch, "all")
            for tag, cell in BODY:
                out.iv(mt, dt, tag, e=_get(cells, cell, "Update"))
            # by item class; on real records, the other items ask for the newest record
            for cls, ct in (("definition", "DefItems"), ("other", "OtherItems")):
                for tag, cell in BODY:
                    e = _get(block, "cells", branch, cls, cell, "Update")
                    out.iv(mt, dt, ct, tag, e=e)
                e = _get(block, "contrasts", branch, cls, "update_BxD_rule_Dsv")
                out.iv(mt, dt, ct, "BxD", e=e, f=pp)
                for tag, cell in (("None", NONE), ("Key", KEY)):
                    e = _get(block, "cells", branch, cls, cell, "Selected")
                    out.iv(mt, dt, ct, "Sel", tag, e=e)
            out.iv(mt, dt, "BxD", e=_get(diffs, "update_BxD_rule_Dsv"), f=pp)
            out.iv(mt, dt, "Gain", e=_get(diffs, "update_checked_minus_none"), f=pp)
            out.iv(mt, dt, "KeyAlone", e=_get(diffs, "update_B_rule_D0"), f=pp)
            out.iv(mt, dt, "KeyWithProg", e=_get(diffs, "update_B_rule_Dsv"), f=pp)
            out.iv(mt, dt, "VsSource", e=_get(diffs, "update_rule_minus_source_Dsv"), f=pp)
            out.iv(mt, dt, "Missed", e=_get(cells, KEY, "MissedLast"))
            out.iv(mt, dt, "StartRight", e=_get(cells, BOTH, "StartRight"))
            out.iv(mt, dt, "Kept", e=_get(cells, BOTH, "Kept"))
            out.iv(mt, dt, "KeptSource", e=_get(cells, SOURCE, "Kept"))
            out.put(mt, dt, "Saved", value=pct(saved(block, branch)))
            out.put(mt, dt, "Items", value=_items(_get(cells, BOTH, "Update")))
    # over the synthetic test worlds of both models: the most changes missed, the share saved
    syn = [(blocks.get(f"{m}_syn"), b) for m, _, _ in MODELS for b in ("src", "def", "orphan")]
    missed = [_get(b, "cells", s, "all", KEY, "MissedLast", "est") for b, s in syn]
    share = [saved(b, s) for b, s in syn]
    done = None not in missed and None not in share
    out.put("MissedMax", value=pct(max(missed)) if done else MISSING)
    out.put("SavedMin", value=pct(min(share), 0) if done else MISSING)  # type: ignore[type-var]
    out.put("SavedMax", value=pct(max(share), 0) if done else MISSING)  # type: ignore[type-var]
    for name, tag in (("qw_syn", "Test"), ("qw_rep", "Fresh")):
        diffs = _get(blocks.get(name), "contrasts", "orphan", "other")
        cells = _get(blocks.get(name), "cells", "orphan", "other")
        for key, kt in CHECK:
            out.iv("Check", tag, kt, e=_get(diffs, f"update_check_{key}"), f=pp)
        out.iv("Check", tag, "Without", e=_get(cells, "holdmem_D1sB1_rule", "Update"))
        out.iv("Check", tag, "With", e=_get(cells, BOTH, "Update"))
        out.iv("Check", tag, "Writer", e=_get(cells, KEY, "Update"))
        whole = _get(blocks.get(name), "contrasts", "orphan", "all")
        out.iv("Check", tag, "BxDWithout", e=_get(whole, "update_BxD_rule_Ds"), f=pp)
        out.iv("Check", tag, "BxDWith", e=_get(whole, "update_BxD_rule_Dsv"), f=pp)
        # over all items, with the program key, after each shift
        for dt, branch in (("Src", "src"), ("Def", "def"), ("Del", "orphan")):
            by = _get(blocks.get(name), "contrasts", branch, "all")
            out.iv("Check", tag, dt, "All", e=_get(by, "update_check_rule"), f=pp)
    return dict(out)


def _items(e: Any) -> str:
    n = _get(e, "n_items")
    return MISSING if n is None else f"{int(n):,}"


def _cell(e: Any) -> str:
    est = _get(e, "est")
    return MISSING if est is None else "---" if est != est else _num(est)


def _signed(e: Any) -> str:
    est = _get(e, "est")
    return MISSING if est is None else _num(est, sign=True)


def body_table(blocks: Mapping[str, Block]) -> str:
    """The body table, both models side by side; the caption and label are in the section. The
    intervals and the cells with one fix are in the full tables."""
    head = " & ".join(rf"\multicolumn{{4}}{{c}}{{{label}}}" for _, _, label in MODELS)
    names = r"\multicolumn{1}{c}{none} & \multicolumn{1}{c}{both} & \multicolumn{1}{c}{exact} & "
    names += r"\multicolumn{1}{c}{$B{\times}D$}"
    lines = [
        r"\begin{mttabular}{@{}l N{00.0}N{00.0}N{100.0}r @{\hspace{8pt}} "
        r"N{00.0}N{00.0}N{100.0}r@{}}",
        r"\toprule",
        rf"& {head} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        rf"Changes & {names} & {names} \\",
        r"\midrule",
    ]
    for _, suffix, branch, name in DATA:
        row = [name]
        for m, _, _ in MODELS:
            block = blocks.get(f"{m}_{suffix}")
            cells = _get(block, "cells", branch, "all")
            row += [_cell(_get(cells, c, "Update")) for c in (NONE, BOTH, EXACT)]
            row.append(_signed(_get(block, "contrasts", branch, "all", "update_BxD_rule_Dsv")))
        lines.append(" & ".join(row) + r" \\")
        if name == "deletion":
            lines.append(r"\addlinespace[2pt]")
    return "\n".join([*lines, r"\bottomrule", r"\end{mttabular}", ""])


def interaction_table(blocks: Mapping[str, Block]) -> str:
    lines = [
        r"\mtpairwidths{$+$00.0}{[$+$00.0,\,$+$00.0]}",
        r"\begin{mttabular}{@{}ll ccc@{}}",
        r"\toprule",
        r"Model & Changes & all items & definition items & other items \\",
    ]
    for m, _, label in MODELS:
        lines.append(r"\midrule")
        for i, (_, suffix, branch, name) in enumerate((*DATA, *REAL_DEF)):
            by = _get(blocks.get(f"{m}_{suffix}"), "contrasts", branch)
            es = [_get(by, c, "update_BxD_rule_Dsv") for c in ("all", "definition", "other")]
            row = [label if i == 0 else "", name, *(_pair(e, sign=True) for e in es)]
            lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{mttabular}", ""])


def full_table(blocks: Mapping[str, Block], m: str) -> str:
    lines = [
        r"\begin{mttabular}{@{}ll N{0,000}N{00.0}N{100.0}N{0,000} "
        r"N{100.0}N{100.0}N{100.0} N{100.0}N{100.0}@{}}",
        r"\toprule",
        r"& & & \multicolumn{3}{c}{Detection} & \multicolumn{3}{c}{\mthead{Update}{\%}} & "
        r"\multicolumn{2}{c@{}}{\mthead{Unchanged items}{\%}} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
        r"Changed items & Cell $(D,B)$ & \multicolumn{1}{c}{$n$} & \multicolumn{1}{c}{$m$ (\%)} & "
        r"\multicolumn{1}{c}{Needless (\%)} & \multicolumn{1}{c}{Re-derived} & "
        r"\multicolumn{1}{c}{all} & \multicolumn{1}{c}{definition} & \multicolumn{1}{c}{other} & "
        r"\multicolumn{1}{c}{Stability} & \multicolumn{1}{c@{}}{still right} \\",
    ]
    for _, suffix, branch, name in (*DATA, *REAL_DEF):
        block = blocks.get(f"{m}_{suffix}")
        lines.append(r"\midrule")
        for i, (label, cell) in enumerate(FULL):
            by = {c: _get(block, "cells", branch, c, cell) for c in ("all", "definition", "other")}
            key = "B1" in cell
            n = _get(block, "rederivations", branch, cell, "invalidated")
            row = [
                name if i == 0 else "",
                label,
                _items(_get(by["all"], "Update")) if i == 0 else "",
                _cell(_get(by["all"], "MissedLast")) if key else r"\mtna",
                _cell(_get(by["all"], "FalseInvalidation")) if key else r"\mtna",
                (MISSING if n is None else f"{n:,}") if key else r"\mtna",
                *(_cell(_get(by[c], "Update")) for c in ("all", "definition", "other")),
                _cell(_get(by["all"], "Stability")),
                _cell(_get(by["all"], "Kept")),
            ]
            lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{mttabular}", ""])


def files(blocks: Mapping[str, Block]) -> dict[str, str]:
    top = f"% generated by {MODULE}; do not edit\n"
    macros = "".join(_macro(k, v) + "\n" for k, v in numbers(blocks).items())
    return {
        "programkey_numbers.tex": top + macros,
        "tab_programkey.tex": top + body_table(blocks),
        "tab_programkey_bxd.tex": top + interaction_table(blocks),
        "tab_programkey_full_ds.tex": top + full_table(blocks, "ds"),
        "tab_programkey_full_qw.tex": top + full_table(blocks, "qw"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names = [f"{m}_{s}" for m, _, _ in MODELS for s in ("syn", "git", "enr")] + ["qw_rep"]
    found = {n: read_json(a.analysis_dir / f"{n}.json") for n in names}
    for file, text in files(found).items():
        (a.out / file).write_text(text)
    print("staged:", ", ".join(n for n, b in found.items() if b) or "none")
