"""Side-by-side metric averages for several experiments (same dataset), optionally per category.

  .venv/bin/python -m retail.evals.compare qa-baseline qa-fix1-usd qa-fix2-keyword [--by category] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from retail.evals.report import load


def averages(rows, keyfn=None):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g = keyfn(r) if keyfn else "all"
        for m, (v, _) in r["scores"].items():
            acc[g][m].append(v)
    return {g: {m: (sum(v) / len(v), len(v)) for m, v in ms.items()} for g, ms in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("--by", default=None, help="dataset field to group by, e.g. category")
    ap.add_argument("--json")
    a = ap.parse_args()
    data = {e: load(e) for e in a.experiments}
    keyfn = (lambda r: r["data"].get(a.by)) if a.by else None
    res = {e: averages(rows, keyfn) for e, rows in data.items()}
    groups = sorted({g for v in res.values() for g in v})
    metrics = sorted({m for v in res.values() for g in v.values() for m in g})
    out = {}
    for g in groups:
        print(f"\n[{g}]  " + "  ".join(f"{e[:22]:>22s}" for e in a.experiments))
        for m in metrics:
            cells = [res[e].get(g, {}).get(m) for e in a.experiments]
            if not any(cells):
                continue
            out.setdefault(g, {})[m] = {e: c[0] if c else None for e, c in zip(a.experiments, cells)}
            print(f"  {m:26s}" + "".join(f"{(f'{c[0]:.3f} (n={c[1]})' if c else '-'):>24s}" for c in cells))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
