"""Summarise an Opik experiment: metric averages overall and per category, plus the worst items.

  .venv/bin/python -m retail.evals.report qa-baseline [--worst 8]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import opik

from retail import config


def load(name: str) -> list[dict]:
    exps = [e for e in opik.Opik(project_name=config.OPIK_PROJECT).get_experiments_by_name(name) if e.name == name]
    exp = exps[-1]  # lookup matches by prefix; keep exact names only
    rows = []
    for it in exp.get_items():
        d = it.dataset_item_data or {}
        rows.append({"data": d, "out": it.evaluation_task_output or {}, "trace_id": it.trace_id,
                     "scores": {f["name"]: (f["value"], f.get("reason")) for f in it.feedback_scores}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--worst", type=int, default=8)
    ap.add_argument("--json", help="also write the summary to this path")
    a = ap.parse_args()
    rows = load(a.name)
    is_qa = "question" in rows[0]["data"]
    group = (lambda r: r["data"]["category"]) if is_qa else (
        lambda r: "next buy is a repeat" if r["data"].get("held_out_all_repeat") else
        "some repeat" if r["data"].get("held_out_has_repeat") else "all new products")
    metrics = sorted({m for r in rows for m in r["scores"]})

    def avg(rs, m):
        v = [r["scores"][m][0] for r in rs if m in r["scores"]]
        return (sum(v) / len(v), len(v)) if v else (None, 0)

    summary = {"experiment": a.name, "n_items": len(rows), "overall": {}, "by_group": {}}
    print(f"\n{a.name}: {len(rows)} items\n")
    print(f"{'metric':28s} {'avg':>6s} {'n':>4s}")
    for m in metrics:
        v, n = avg(rows, m)
        summary["overall"][m] = {"avg": v, "n": n}
        print(f"{m:28s} {v:6.3f} {n:4d}")
    groups = defaultdict(list)
    for r in rows:
        groups[group(r)].append(r)
    print("\nby group:")
    for g, rs in sorted(groups.items()):
        cells = {m: avg(rs, m) for m in metrics}
        summary["by_group"][g] = {"n": len(rs), **{m: c[0] for m, c in cells.items() if c[1]}}
        print(f"  {g:24s} n={len(rs):3d}  " + "  ".join(f"{m}={c[0]:.2f}" for m, c in cells.items() if c[1]))

    key = "constraint_compliance" if is_qa else "reason_faithfulness"
    worst = sorted((r for r in rows if key in r["scores"]), key=lambda r: r["scores"][key][0])[:a.worst]
    print(f"\nworst by {key}:")
    for r in worst:
        label = r["data"].get("question") or r["data"].get("shopper")
        print(f"- [{r['scores'][key][0]:.2f}] {label}\n    {str(r['scores'][key][1])[:260]}\n    trace {r['trace_id']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
